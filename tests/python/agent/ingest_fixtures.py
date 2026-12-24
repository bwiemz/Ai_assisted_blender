# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Meshes like image-to-3D services make them, for the ``agent.ingest`` tests: a humanoid that is a
remeshed union of capsules (triangles, one base-colour image texture, Z up, facing -Y, feet
pointing -Y), an asymmetric blob, a sphere with known defects, and textured spheres for
segmenting, de-lighting and colour transfer. Colours are display (sRGB-encoded) values unless
named linear.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

__all__ = (
    "CAP",
    "COLOURS",
    "HAIR",
    "SKIN",
    "Lit",
    "Messy",
    "blob",
    "checker_sphere",
    "export_glb",
    "humanoid",
    "lab",
    "luminance",
    "messy_sphere",
    "painted_sphere",
    "pixels",
    "signed_volume",
    "striped_icosphere",
    "stripes",
    "to_display",
    "to_linear",
)

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

# One side's capsules (start, end, radius), mirrored to the other; Z up, facing -Y.
_SIDE = (
    ((0.1, 0.0, 0.1), (0.1, 0.0, 0.85), 0.075),  # leg
    ((0.1, 0.04, 0.05), (0.1, -0.16, 0.05), 0.055),  # foot, toes to -Y
    ((0.21, 0.0, 1.36), (0.3, 0.0, 0.86), 0.05),  # arm, A-pose
)
# On the middle: (start, end, radius); a start equal to its end is a ball.
_MIDDLE = (
    ((0.0, 0.0, 0.92), (0.0, 0.0, 1.32), 0.16),  # torso
    ((0.0, 0.0, 1.38), (0.0, 0.0, 1.46), 0.06),  # neck
    ((0.0, -0.01, 1.56), (0.0, -0.01, 1.56), 0.12),  # head
    ((-0.12, 0.0, 1.36), (0.12, 0.0, 1.36), 0.07),  # shoulders
    ((-0.1, 0.0, 0.88), (0.1, 0.0, 0.88), 0.11),  # hips
)
#: Metaball field threshold: lower grows each part towards its radius and blends the joints.
_THRESHOLD = 0.3
#: Base colour by height band (fraction of the height, from the bottom): shoes, trousers, shirt,
#: skin, hair.
COLOURS = (
    (0.06, (0.18, 0.1, 0.06)),
    (0.52, (0.1, 0.18, 0.45)),
    (0.83, (0.85, 0.85, 0.8)),
    (0.93, (0.95, 0.72, 0.6)),
    (1.01, (0.75, 0.12, 0.1)),
)


def _metaball_mesh(name: str, parts: list[tuple[Vector, Vector, float]], resolution: float,
                   threshold: float = _THRESHOLD) -> bpy.types.Mesh:
    mball = bpy.data.metaballs.new(f"{name}_ball")
    mball.threshold = threshold
    mball.resolution = resolution
    mball.render_resolution = resolution
    for start, end, radius in parts:
        if (end - start).length < 1e-9:
            element = mball.elements.new(type='BALL')
        else:
            element = mball.elements.new(type='CAPSULE')
            element.size_x = (end - start).length / 2.0
            element.rotation = Vector((1.0, 0.0, 0.0)).rotation_difference(end - start)
        element.co = (start + end) / 2.0
        element.radius = radius
    holder = bpy.data.objects.new(f"{name}_ball", mball)
    bpy.context.scene.collection.objects.link(holder)
    evaluated = holder.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = bpy.data.meshes.new_from_object(evaluated)
    bpy.data.objects.remove(holder)
    bpy.data.metaballs.remove(mball)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    _ = bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    mesh.name = name
    return mesh


def _texture(obj: bpy.types.Object, size: int = 128) -> bpy.types.Image:
    """Cylindrical UVs (v = height) and a packed image banded by ``COLOURS``."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    low, high = co.min(axis=0), co.max(axis=0)
    points = co[corner_verts]
    u = np.arctan2(points[:, 1], points[:, 0]) / (2.0 * math.pi) + 0.5
    v = (points[:, 2] - low[2]) / max(float(high[2] - low[2]), 1e-9)
    layer = mesh.uv_layers.new(name="UVMap")
    assert layer is not None
    layer.uv.foreach_set("vector", np.column_stack((u, v)).astype(np.float32).ravel())

    rows = (np.arange(size) + 0.5) / size
    rgb = np.ones((size, size, 3))
    for row, height in enumerate(rows):
        rgb[row, :, :] = next(colour for top, colour in COLOURS if height < top)
    image = _image(f"{obj.name}_basecolor", rgb)
    _material(obj, image)
    return image


def _image(name: str, rgb: Floats) -> bpy.types.Image:
    """A packed 8-bit sRGB image of ``rgb`` (H x W x 3 display values, bottom row first)."""
    height, width = rgb.shape[:2]
    image = bpy.data.images.new(name, width, height)
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    image.pixels.foreach_set(rgba.ravel())  # pyright: ignore[reportArgumentType] (takes any buffer)
    image.pack()
    return image


def _material(obj: bpy.types.Object, image: bpy.types.Image) -> None:
    """A Principled material whose base colour is ``image``, on ``obj``."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    material = bpy.data.materials.new(f"{obj.name}_material")
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
    texture = tree.nodes.new("ShaderNodeTexImage")
    assert isinstance(texture, bpy.types.ShaderNodeTexImage)
    texture.image = image
    outputs = texture.outputs
    assert outputs is not None
    colour, base = outputs.get("Color"), shader.inputs.get("Base Color")
    assert colour is not None and base is not None
    _ = tree.links.new(colour, base)
    mesh.materials.append(material)


def humanoid(*, resolution: float = 0.03, name: str = "Generated", texture: bool = True) -> bpy.types.Object:
    """
    A humanoid about 1.63 m tall as a generator leaves it: one closed triangle mesh (a metaball
    union of capsules), Z up, facing -Y, feet 0.2 m apart pointing -Y, mirror-symmetric in X.
    ``resolution`` 0.03 gives about 4.4k triangles, 0.008 about 60k.
    """
    obj = bpy.data.objects.new(name, _metaball_mesh(name, _humanoid_parts(), resolution))
    bpy.context.scene.collection.objects.link(obj)
    if texture:
        _ = _texture(obj)
    return obj


def _humanoid_parts() -> list[tuple[Vector, Vector, float]]:
    parts: list[tuple[Vector, Vector, float]] = []
    for start, end, radius in _SIDE:
        for side in (1.0, -1.0):
            parts.append((Vector((start[0] * side, start[1], start[2])), Vector((end[0] * side, end[1], end[2])),
                          radius))
    parts.extend((Vector(start), Vector(end), radius) for start, end, radius in _MIDDLE)
    return parts


def blob(*, seed: int = 1, name: str = "Blob", resolution: float = 0.04) -> bpy.types.Object:
    """An asymmetric lump: six balls of random sizes at random places."""
    rng = np.random.default_rng(seed)
    parts = [(Vector(centre), Vector(centre), float(radius))
             for centre, radius in zip(rng.uniform(-0.4, 0.4, (6, 3)).tolist(), rng.uniform(0.15, 0.35, 6).tolist(),
                                       strict=True)]
    obj = bpy.data.objects.new(name, _metaball_mesh(name, parts, resolution))
    bpy.context.scene.collection.objects.link(obj)
    return obj


@dataclass
class Messy:
    """A mesh with known defects and what ``ingest.clean`` must report for it."""

    obj: bpy.types.Object
    expected: dict[str, int] = field(default_factory=dict)


def messy_sphere(name: str = "Messy") -> Messy:
    """
    A 16 x 8 UV sphere (radius 1) as a triangle-and-quad soup, every face with its own vertices,
    plus: 3 holes (4, 6 and 8 edges), 10 faces wound the wrong way, 5 faces duplicated, 4
    triangles with two corners at one place, 2 smaller faces lying on others (z-fighting) and 7
    loose vertices.
    """
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0)
    bm.verts.ensure_lookup_table()
    positions: list[tuple[float, ...]] = [v.co[:] for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    centres = [f.calc_center_median() for f in bm.faces]
    bm.free()

    # Rings from the top (0: the triangle fan) and segments by angle.
    heights = sorted({round(c.z, 6) for c in centres}, reverse=True)
    ring = [heights.index(round(c.z, 6)) for c in centres]
    segment = [int((math.atan2(c.y, c.x) % (2.0 * math.pi)) / (2.0 * math.pi) * 16) for c in centres]
    at = {(ring[i], segment[i]): i for i in range(len(faces))}
    assert len(at) == len(faces) == 128 and len(positions) == 114

    holes = [at[1, 0], at[3, 5], at[3, 6], at[5, 10], at[5, 11], at[5, 12]]
    flipped = {at[0, s] for s in (1, 3, 5, 7, 9)} | {at[1, s] for s in (4, 6, 8, 10, 12)}
    duplicated = [at[2, s] for s in (1, 4, 8, 11, 14)]
    decal_under = [at[4, 0], at[4, 5]]
    degenerate_on = [at[6, s] for s in (2, 7, 13, 15)]

    kept = [i for i in range(len(faces)) if i not in holes]
    polygons: list[list[tuple[float, ...]]] = []
    for i in kept:
        corners = [positions[v] for v in faces[i]]
        polygons.append(corners[::-1] if i in flipped else corners)
    polygons.extend([positions[v] for v in faces[i]] for i in duplicated)
    for i in degenerate_on:
        a, b = positions[faces[i][0]], positions[faces[i][1]]
        polygons.append([a, b, b])
    for i in decal_under:
        corners = np.array([positions[v] for v in faces[i]])
        middle = corners.mean(axis=0)
        polygons.append([tuple(middle + 0.5 * (c - middle)) for c in corners])

    verts: list[tuple[float, ...]] = [corner for polygon in polygons for corner in polygon]
    soup: list[list[int]] = []
    start = 0
    for polygon in polygons:
        soup.append(list(range(start, start + len(polygon))))
        start += len(polygon)
    loose: list[tuple[float, ...]] = [(3.0 + i, 0.5 * i, 0.0) for i in range(7)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts + loose, [], soup)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return Messy(obj, {
        "merged_vertices": len(verts) - (114 + 8),
        "removed_loose": 7,
        "removed_degenerate": 4,
        "removed_duplicate_faces": 5,
        "z_fighting_faces": 2,
        "holes_filled": 3,
        "flipped_fixed": 10,
        "components": 1,
    })


def signed_volume(obj: bpy.types.Object) -> float:
    """The volume the faces enclose, positive when they face outward (object space)."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    mesh.calc_loop_triangles()
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    a, b, c = (co.reshape(-1, 3)[tris.reshape(-1, 3)[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def export_glb(objects: list[bpy.types.Object], path: Path) -> None:
    """Export ``objects`` (and nothing else) as a binary glTF."""
    # The scene's objects, not the view layer's: its list keeps a removed object (the metaball
    # holder) as None until it next syncs.
    for other in bpy.context.scene.objects:
        other.select_set(other in objects)
    _ = bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB', use_selection=True,
                                  export_cameras=True, export_lights=True)


# ---------------------------------------------------------------------------------------------
# Colour


def to_linear(rgb: npt.ArrayLike) -> Floats:
    """sRGB-encoded values to linear."""
    c = np.asarray(rgb, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_display(rgb: npt.ArrayLike) -> Floats:
    """Linear values to sRGB-encoded."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def luminance(linear: npt.ArrayLike) -> Floats:
    """Rec. 709 luminance of linear RGB (last axis)."""
    return np.asarray(linear, dtype=np.float64) @ np.array([0.2126, 0.7152, 0.0722])


def lab(rgb: npt.ArrayLike) -> Floats:
    """CIELAB (D65) of sRGB-encoded colours (last axis RGB)."""
    xyz = to_linear(rgb) @ np.array([[0.4124, 0.3576, 0.1805],
                                     [0.2126, 0.7152, 0.0722],
                                     [0.0193, 0.1192, 0.9505]]).T
    t = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > (6.0 / 29.0) ** 3, np.cbrt(t), t / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    return np.stack((116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])),
                    axis=-1)


def pixels(image: bpy.types.Image) -> Floats:
    """An image's pixels, H x W x 4, bottom row first."""
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    values = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(int(size[1]), int(size[0]), 4).astype(np.float64)


# ---------------------------------------------------------------------------------------------
# Textured spheres

#: The painted sphere: hair on the cap above z = CAP, skin below.
HAIR = (0.75, 0.12, 0.1)
SKIN = (0.95, 0.72, 0.6)
CAP = 0.6


def _sphere(name: str, *, ico: bool = False) -> bpy.types.Object:
    """A unit UV sphere (64 x 32) or icosphere (5 subdivisions), smooth, with UVs ``UVMap``."""
    bm = bmesh.new()
    _ = bm.loops.layers.uv.new("UVMap")
    if ico:
        _ = bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0, calc_uvs=True)
    else:
        _ = bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.0, calc_uvs=True)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _corners(mesh: bpy.types.Mesh) -> tuple[npt.NDArray[np.int64], Floats]:
    """Each corner's face, and the corner's vertex position."""
    counts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", counts)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return np.repeat(np.arange(len(counts)), counts), co.reshape(-1, 3)[corner_verts].astype(np.float64)


def _draw(mesh: bpy.types.Mesh, values: Floats, size: int, padding: int = 4) -> tuple[Floats, Bools]:
    """Per-corner values drawn through the UVs: (size x size x channels, covered)."""
    channels = values.shape[1]
    image, coverage = _agent.uv_rasterize(mesh, "UVMap", np.ascontiguousarray(values, dtype=np.float32).ravel(),
                                          channels, size, size, padding=padding)
    drawn = np.frombuffer(image, dtype=np.float32).reshape(size, size, channels).astype(np.float64)
    return drawn, np.frombuffer(coverage, dtype=np.uint8).reshape(size, size) > 0


def painted_sphere(*, name: str = "Painted", noise: float = 0.0, seed: int = 0,
                   size: int = 256) -> tuple[bpy.types.Object, Bools]:
    """
    A unit UV sphere whose base-colour image paints each face ``HAIR`` (centre above ``CAP``)
    or ``SKIN``, and a share ``noise`` of the faces a random colour instead. Returns the object
    and which faces are hair.
    """
    obj = _sphere(name)
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    face_of, corner_co = _corners(mesh)
    centres = np.zeros((len(mesh.polygons), 3))
    np.add.at(centres, face_of, corner_co)
    centres /= np.bincount(face_of)[:, None]
    hair = centres[:, 2] > CAP
    colours = np.where(hair[:, None], np.array(HAIR), np.array(SKIN))
    rng = np.random.default_rng(seed)
    noisy = rng.choice(len(colours), round(noise * len(colours)), replace=False)
    colours[noisy] = rng.uniform(0.0, 1.0, (len(noisy), 3))
    rgb, _covered = _draw(mesh, colours[face_of], size)
    _material(obj, _image(f"{name}_basecolor", rgb))
    return obj, hair


@dataclass
class Lit:
    """A sphere textured with a checker albedo, lit or not, and what the texels show."""

    obj: bpy.types.Object
    image: bpy.types.Image
    albedo: Floats  # H x W x 3, linear
    facing: Floats  # H x W: the texel's normal dotted with the light
    covered: Bools  # H x W: texels the UVs cover


def checker_sphere(*, name: str = "Lit", size: int = 256, lit: bool = True) -> Lit:
    """
    A smooth unit sphere whose image is a checker albedo (16 x 8 squares in UV, two colours
    of near-equal luminance) times ``0.65 + 0.35 * n . light`` when ``lit`` (about 3:1 between
    the lit and the dark side): what a generator's texture with painted-in lighting looks like.
    """
    obj = _sphere(name)
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    _face_of, corner_co = _corners(mesh)
    normals, covered = _draw(mesh, corner_co / np.linalg.norm(corner_co, axis=1)[:, None], size)
    normals /= np.maximum(np.linalg.norm(normals, axis=2), 1e-12)[..., None]
    light = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    facing = normals @ light
    texel = (np.arange(size) + 0.5) / size
    squares = (np.floor(texel[None, :] * 16.0) + np.floor(texel[:, None] * 8.0)) % 2.0
    albedo = np.where(squares[..., None] > 0.5, to_linear((0.55, 0.35, 0.25)), to_linear((0.3, 0.42, 0.55)))
    shaded = albedo * (0.65 + 0.35 * facing)[..., None] if lit else albedo
    image = _image(f"{name}_basecolor", to_display(shaded))
    _material(obj, image)
    return Lit(obj, image, albedo, facing, covered)


def stripes(points: npt.ArrayLike) -> Floats:
    """The striped icosphere's colour at world points: bands along Z, blended smoothly."""
    z = np.asarray(points, dtype=np.float64)[..., 2]
    t = (0.5 + 0.5 * np.sin(3.0 * math.pi * z))[..., None]
    return (1.0 - t) * np.array([0.85, 0.2, 0.15]) + t * np.array([0.15, 0.35, 0.8])


def striped_icosphere(*, name: str = "Striped", size: int = 1024) -> bpy.types.Object:
    """A unit icosphere (5 subdivisions) whose image is ``stripes`` of each texel's 3D point."""
    obj = _sphere(name, ico=True)
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    _face_of, corner_co = _corners(mesh)
    points, _covered = _draw(mesh, corner_co, size)
    _material(obj, _image(f"{name}_basecolor", stripes(points)))
    return obj
