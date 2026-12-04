# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Meshes like image-to-3D services make them, for the ``agent.ingest`` tests: a humanoid that is a
remeshed union of capsules (triangles, one base-colour image texture, Z up, facing -Y, feet
pointing -Y), an asymmetric blob, and a sphere with known defects.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

__all__ = (
    "COLOURS",
    "Messy",
    "blob",
    "export_glb",
    "humanoid",
    "messy_sphere",
    "signed_volume",
)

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

    image = bpy.data.images.new(f"{obj.name}_basecolor", size, size)
    rows = (np.arange(size) + 0.5) / size
    pixels = np.ones((size, size, 4), dtype=np.float32)
    for row, height in enumerate(rows):
        pixels[row, :, :3] = next(colour for top, colour in COLOURS if height < top)
    image.pixels.foreach_set(pixels.ravel())  # pyright: ignore[reportArgumentType] (takes any buffer)
    image.pack()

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
    return image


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
    for other in bpy.context.view_layer.objects:
        other.select_set(other in objects)
    _ = bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB', use_selection=True,
                                  export_cameras=True, export_lights=True)
