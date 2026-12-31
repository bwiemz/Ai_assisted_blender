# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Type stub for BlenderAgent's native ``_agent`` module (source/blender/python/agent).

Keep in step with the ``PyMethodDef`` tables there: add each new native function here when it
lands, with the same argument names and the same positional/keyword rules as its parser.
"""

from collections.abc import Callable, Sequence
from typing import Any, TypeAlias

from bpy.types import Context, Curves, Image, Mesh, PointCloud
from mathutils import Matrix

__version__: str

_Matrix: TypeAlias = Matrix | Sequence[float] | Sequence[Sequence[float]]
_RGBA: TypeAlias = Sequence[float]

def mesh_health(
    mesh: Mesh,
    uv_map: str | None = None,
    texture_size: int = 0,
    self_intersections: bool = True,
    max_pairs: int = 1000,
    matrix: _Matrix | None = None,
) -> dict[str, Any]: ...
def uv_islands(mesh: Mesh, uv_map: str) -> bytes: ...
def uv_upright(points: Any, offsets: Any) -> bytes: ...
def uv_skyline(sizes: Any, order: Any) -> bytes | None: ...
def uv_borders_cross(starts: Any, ends: Any, offsets: Any) -> bytes: ...
def uv_face_priority(mesh: Mesh, uv_map: str) -> bytes: ...
def raster_view(
    mesh: Mesh,
    matrix: _Matrix,
    width: int,
    height: int,
    mode: str,
    *,
    view_matrix: _Matrix | None = None,
    attribute: str | None = None,
    uv_map: str | None = None,
    wire: bool = False,
    wire_color: _RGBA = (0.0, 0.0, 0.0, 1.0),
    background: _RGBA = (0.18, 0.18, 0.18, 1.0),
    color_buffer: Any = None,
    depth_buffer: Any = None,
    id_seed: int = 0,
    tri_buffer: Any = None,
    bary_buffer: Any = None,
    object_buffer: Any = None,
    skip_attribute: str | None = None,
    positions: Any = None,
) -> bytes | None: ...
def sculpt_stroke(
    mesh: Mesh,
    brush: str,
    points: Any,
    radius: float,
    strength: float,
    *,
    pressure: Any = None,
    falloff: str = "SMOOTH",
    spacing: float = 0.2,
    symmetry: str = "",
    normal_radius: float = 0.5,
    front_faces_only: bool = False,
    use_mask: bool = True,
    layer_key: str | None = None,
    invert: bool = False,
    use_index: bool = False,
) -> dict[str, Any]: ...
def sculpt_index_info(mesh: Mesh, /) -> dict[str, Any]: ...
def sculpt_index_drop(mesh: Mesh, /) -> None: ...
def sculpt_query(mesh: Mesh, center: Sequence[float], radius: float, *, layer_key: str | None = None) -> bytes: ...
def sculpt_gather(mesh: Mesh, indices: Any, *, layer_key: str | None = None) -> tuple[bytes, bytes]: ...
def sculpt_offset(mesh: Mesh, indices: Any, offsets: Any, *, layer_key: str | None = None) -> None: ...
def sculpt_area_normal(
    mesh: Mesh, matrix: Any, center: Any, radius: float, *, layer_key: str | None = None
) -> tuple[float, float, float] | None: ...
def quad_remesh(
    mesh: Mesh,
    target_faces: int,
    *,
    guide_edges: Any = None,
    density: Any = None,
    preserve_sharp: bool = False,
    preserve_boundary: bool = True,
    seed: int = 0,
) -> dict[str, Any]: ...
def distance_transform(mask: Any, width: int, height: int) -> bytes: ...
def uv_rasterize(
    mesh: Mesh,
    uv_map: str,
    values: Any,
    channels: int,
    width: int,
    height: int,
    *,
    padding: int = 2,
    face_mask: Any = None,
    face_priority: Any = None,
) -> tuple[bytes, bytes]: ...
def uv_dilate(pixels: Any, width: int, height: int, channels: int, padding: int) -> bytes: ...
def voxel_bind(
    mesh: Mesh,
    bones: Any,
    *,
    resolution: int = 128,
    falloff: float = 4.0,
    max_influences: int = 4,
    smooth_iterations: int = 3,
    skip_outside: bool = False,
) -> tuple[bytes, int, list[int], float]: ...
def voxelize(mesh: Mesh, matrix: _Matrix, resolution: int) -> dict[str, Any]: ...
def bake_mesh_maps(
    low: Mesh,
    uv_map: str,
    width: int,
    height: int,
    maps: Sequence[str],
    *,
    low_matrix: _Matrix,
    high: Mesh | Sequence[Mesh] | None = None,
    high_matrix: _Matrix | Sequence[_Matrix] | None = None,
    cage_extrusion: float = 0.0,
    cage_positions: Any = None,
    skew: Any = None,
    max_distance: float = 0.0,
    ao_distance: float = 0.0,
    samples: int = 64,
    tangents: Any = None,
    ids: Any = None,
    colors: Any = None,
    seed: int = 0,
    padding: int = 4,
    uncovered: float = 0.0,
) -> dict[str, bytes]: ...
def checkpoint_push(name: str, context: Context, /) -> int: ...
def checkpoint_restore(name: str, context: Context, /) -> None: ...
def checkpoint_drop(name: str, /) -> None: ...
def checkpoint_list() -> list[tuple[str, int]]: ...
def checkpoint_clear() -> None: ...
def xpbd_solve(
    positions: Any,
    inv_mass: Any,
    *,
    edges: Any = None,
    edge_rest: Any = None,
    edge_compliance: Any = None,
    bends: Any = None,
    bend_rest: Any = None,
    bend_compliance: Any = 0.0,
    attach: Any = None,
    attach_rest: Any = None,
    attach_compliance: float = 0.0,
    attach_ramp: int = 0,
    pins: Any = None,
    pin_targets: Any = None,
    colliders: Sequence[tuple[Any, Any] | tuple[Any, Any, Any]] = (),
    thickness: Any = 0.005,
    friction: float = 0.3,
    self_radius: float = 0.0,
    gravity: Sequence[float] = (0.0, 0.0, -9.81),
    dt: float = 1.0 / 60.0,
    substeps: int = 10,
    steps: int = 60,
    damping: float = 0.01,
    velocities: Any = None,
    radius: Any = None,
    contact_friction: float = 0.0,
    volumes: Sequence[tuple[Any, float, float]] = (),
    frames_out: Callable[[int, Any], object] | None = None,
    contact_iterations: int = 1,
) -> dict[str, Any]: ...
def tex_noise(
    width: int,
    height: int,
    *,
    kind: str = "PERLIN",
    scale: int = 4,
    octaves: int = 1,
    roughness: float = 0.5,
    seed: int = 0,
    offset: Sequence[float] = (0.0, 0.0),
) -> bytes: ...
def tex_tile_sample(
    width: int,
    height: int,
    pattern: Any,
    pattern_width: int,
    pattern_height: int,
    *,
    x_count: int = 4,
    y_count: int = 4,
    scale: float = 1.0,
    scale_random: float = 0.0,
    rotation: float = 0.0,
    rotation_random: float = 0.0,
    row_offset: float = 0.0,
    offset_random: float = 0.0,
    position_random: float = 0.0,
    mask_probability: float = 0.0,
    luminance_random: float = 0.0,
    seed: int = 0,
    blend: str = "MAX",
    offset: Sequence[float] = (0.0, 0.0),
) -> bytes: ...
def tex_flood_fill(
    mask: Any,
    width: int,
    height: int,
    *,
    threshold: float = 0.5,
    diagonal: bool = False,
    seed: int = 0,
    offset: Sequence[float] = (0.0, 0.0),
) -> dict[str, Any]: ...
def noise_at(points: Any, seed: int, /) -> bytes: ...
def cloud_light(
    width: int,
    height: int,
    each: int,
    places: Any,
    suns: Any,
    *,
    span: float,
    size: float = 1.6,
    stretch: float = 1.2,
    much: float = 0.6,
    soft: float = 0.12,
    crisp: float = 0.6,
    flat: float = 0.8,
    torn: float = 0.5,
    dense: float = 16.0,
    seed: int = 0,
) -> bytes: ...
def mask_fill_holes(mask: Any, width: int, height: int) -> bytes: ...
def tex_slope_blur(
    image: Any,
    slope: Any,
    width: int,
    height: int,
    *,
    intensity: float = 0.05,
    samples: int = 8,
    mode: str = "BLUR",
) -> bytes: ...
def tex_distance(
    mask: Any,
    width: int,
    height: int,
    *,
    threshold: float = 0.5,
    max_distance: float = 0.0,
) -> bytes: ...
def terrain_hydraulic(
    heights: Any,
    width: int,
    height: int,
    *,
    cell_size: float = 1.0,
    droplets: int = 0,
    max_steps: int = 64,
    inertia: float = 0.3,
    capacity: float = 4.0,
    min_slope: float = 0.01,
    erode: float = 0.3,
    deposit: float = 0.3,
    evaporate: float = 0.02,
    gravity: float = 4.0,
    friction: float = 0.1,
    radius: int = 3,
    seed: int = 0,
) -> dict[str, Any]: ...
def terrain_thermal(
    heights: Any,
    width: int,
    height: int,
    *,
    cell_size: float = 1.0,
    talus_angle: float = 35.0,
    iterations: int = 50,
    strength: float = 0.5,
) -> dict[str, Any]: ...
def terrain_flow(heights: Any, width: int, height: int, *, cell_size: float = 1.0, exponent: float = 0.0) -> bytes: ...
def terrain_drainage(heights: Any, width: int, height: int, *, cell_size: float = 1.0) -> dict[str, bytes]: ...
def surface_distances(
    points: Any,
    surface: Mesh | Sequence[Mesh],
    *,
    matrix: _Matrix | Sequence[_Matrix] | None = None,
) -> bytes: ...
def dense_extract(
    mesh: Mesh,
    target: Mesh,
    *,
    faces: Any = None,
    vert_mask: Any = None,
) -> dict[str, Any]: ...
def dense_merge(
    mesh: Mesh,
    patch: Mesh,
    faces: Any,
    region_hash: int,
    *,
    material_map: Any = None,
    spatial_order: bool = False,
) -> dict[str, Any]: ...
def dense_transform(mesh: Mesh, mask: Any, matrix: _Matrix) -> int: ...
def dense_smooth(mesh: Mesh, mask: Any, iterations: int = 1, factor: float = 0.5) -> int: ...
def dense_delete(mesh: Mesh, mask: Any) -> dict[str, int]: ...
def dense_fill(mesh: Mesh, name: str, mask: Any, value: float | Sequence[float]) -> int: ...
def dense_read(mesh: Mesh, name: str) -> tuple[bytes, str, int]: ...
def dense_inside(mesh: Mesh, matrix: _Matrix, *,
                 sphere: tuple[float, float, float, float] | None = None,
                 box: tuple[float, float, float, float, float, float] | None = None) -> bytes: ...
def dense_vertex_normals(mesh: Mesh) -> bytes: ...
def make_dense(mesh: Mesh, faces: int, *, shape: str = ..., spatial_order: bool = ...) -> dict[str, Any]: ...
def attribute_hashes(data: Mesh | Curves | PointCloud) -> dict[str, bytes]: ...
def spring_simulate(
    parents: Any,
    colliders: Any,
    chain_sizes: Any,
    settings: Any,
    relative: Any,
    axes: Any,
    lengths: Any,
    external: Sequence[float],
    *,
    frames: int,
    dt: float,
) -> tuple[bytes, bytes, float, float]: ...
def edge_paths(vertex_count: int, edges: Any, weights: Any, sources: Any, *, goal: int = -1) -> tuple[bytes, bytes]: ...
def edge_components(count: int, pairs: Any) -> tuple[bytes, bytes]: ...
def unwrap_trials(
    positions: Any,
    corner_verts: Any,
    face_sizes: Any,
    edges: Any,
    seams: Any,
    *,
    method: str = "MINIMUM_STRETCH",
    iterations: int = 10,
) -> bytes: ...
def joint_areas(positions: Any, tris: Any, vert_offsets: Any, tri_offsets: Any, reaches: Any) -> tuple[bytes, bytes]: ...
def rigid_break(
    hull_points: Any,
    hull_offsets: Any,
    hull_piece: Any,
    centers: Any,
    masses: Any,
    frictions: Any,
    bounces: Any,
    anchors: Any,
    bonds: Any,
    bond_values: Any,
    events: Any,
    statics: list[tuple[Any, Any]],
    movers: list[tuple[Any, Any]],
    *,
    frames: int,
    fps: float,
    substeps: int,
    gravity: tuple[float, float, float],
    velocity: tuple[float, float, float],
    spin: tuple[float, float, float],
    floor: float | None,
    seed: int,
) -> tuple[bytes, bytes, bytes]: ...
def contact_pairs(
    positions: Any,
    tris: Any,
    vert_offsets: Any,
    tri_offsets: Any,
    reaches: Any,
    checked: Any,
    tolerance: float,
) -> tuple[bytes, bytes]: ...
def fall_distances(
    positions: Any, tris: Any, vert_offsets: Any, tri_offsets: Any, groups: Any, allowed: float
) -> bytes: ...
def vertex_weights(mesh: Mesh) -> tuple[bytes, bytes, bytes]: ...
def vertex_weights_assign(mesh: Mesh, groups: Any, weights: Any, *, vertices: Any = None) -> None: ...
def surface_tree(positions: Any, tris: Any) -> object: ...
def surface_cast(tree: object, origins: Any, directions: Any, *, reach: float = ...) -> tuple[bytes, bytes]: ...
def surface_nearest(tree: object, points: Any, *, reach: float = ..., ways: Any = None) -> tuple[bytes, bytes, bytes]: ...
def image_read(image: Image, x: int, y: int, width: int, height: int) -> tuple[bytes, int, bool]: ...
def image_write(image: Image, x: int, y: int, width: int, height: int, pixels: Any) -> None: ...
def image_hash(image: Image) -> bytes: ...
