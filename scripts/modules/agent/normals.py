# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Stylized normals and per-vertex data for anime shading: custom normals from a proxy shape (an
ellipsoid over a face gives soft, simple cel shadows) or from another mesh, smooth outline
normals stored in a colour attribute or UV maps, and masks painted from vertex groups.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import bvhtree

from ._numbers import as_float, finite, number

__all__ = (
    "PROXIES",
    "from_proxy",
    "paint_attribute",
    "smooth_normals_to_attribute",
    "transfer",
)

Array = npt.NDArray[np.float64]
Point = Sequence[float]

#: Proxy shapes of ``from_proxy``.
PROXIES: tuple[str, ...] = ("ELLIPSOID", "SPHERE", "OBJECT", "CYLINDER")
_ENCODINGS = ("TANGENT", "OBJECT")
_TARGETS = ("COLOR", "UV")
_CHANNELS = "RGBA"
_TEMP_NAME = "__agent_normals_transfer"


# -----------------------------------------------------------------------------
# Helpers


def _mesh(obj: bpy.types.Object, what: str = "the object") -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{what} {obj.name!r} is not a mesh object (type {obj.type})")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                         "switch to Object mode first")
    return obj.data


def _positions(mesh: bpy.types.Mesh) -> Array:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _rest_positions(mesh: bpy.types.Mesh) -> Array:
    """Vertex positions of the rest shape: the basis key's when the mesh has shape keys."""
    keys = mesh.shape_keys
    if keys is None:
        return _positions(mesh)
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    keys.reference_key.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def _corner_verts(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    return verts


def _corner_normals(mesh: bpy.types.Mesh) -> Array:
    normals = np.zeros(len(mesh.loops) * 3, dtype=np.float64)
    mesh.corner_normals.foreach_get("vector", normals)
    return normals.reshape(-1, 3)


def _normalized(v: Array) -> Array:
    length = np.linalg.norm(v, axis=1)
    return v / np.where(length > 1e-12, length, 1.0)[:, None]


def _group_weights(obj: bpy.types.Object, mesh: bpy.types.Mesh, name: str) -> Array:
    group = obj.vertex_groups.get(name)
    if group is None:
        names = ", ".join(g.name for g in obj.vertex_groups) or "none"
        raise ValueError(f"{obj.name!r} has no vertex group {name!r} (groups: {names})")
    weights = np.zeros(len(mesh.vertices), dtype=np.float64)
    for v in mesh.vertices:
        for g in v.groups:
            if g.group == group.index:
                weights[v.index] = g.weight
    return weights


def _slerp(a: Array, b: Array, t: Array) -> Array:
    """Per row: the unit vector ``t`` of the way along the arc from ``a`` to ``b``."""
    a, b = _normalized(a), _normalized(b)
    cos = np.clip((a * b).sum(axis=1), -1.0, 1.0)
    omega = np.arccos(cos)
    sin = np.sin(omega)
    arc = sin > 1e-6
    safe = np.where(arc, sin, 1.0)
    wa = np.where(arc, np.sin((1.0 - t) * omega) / safe, 1.0 - t)
    wb = np.where(arc, np.sin(t * omega) / safe, t)
    result = wa[:, None] * a + wb[:, None] * b
    # Opposite vectors have no arc between them: jump half way.
    flat = np.linalg.norm(result, axis=1) < 1e-6
    result[flat] = np.where((t[flat] < 0.5)[:, None], a[flat], b[flat])
    return _normalized(result)


def _set_custom_normals(mesh: bpy.types.Mesh, normals: Array) -> None:
    mesh.normals_split_custom_set(normals.tolist())
    mesh.update()


# -----------------------------------------------------------------------------
# Custom normals


def _proxy_object_normals(obj: bpy.types.Object, proxy: bpy.types.Object, points: Array) -> Array:
    """Normals of ``proxy``'s evaluated surface (its own shading, interpolated over the nearest
    triangle) at the points nearest ``points`` (object space of ``obj``), in ``obj``'s space."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = proxy.evaluated_get(depsgraph)
    proxy_mesh = evaluated.to_mesh()
    if proxy_mesh is None or len(proxy_mesh.polygons) == 0:
        evaluated.to_mesh_clear()
        raise ValueError(f"the proxy {proxy.name!r} has no faces")
    try:
        proxy_mesh.calc_loop_triangles()
        tris = np.zeros(len(proxy_mesh.loop_triangles) * 3, dtype=np.int32)
        proxy_mesh.loop_triangles.foreach_get("loops", tris)
        tris = tris.reshape(-1, 3)
        corner_vert = _corner_verts(proxy_mesh)
        to_world = np.array(proxy.matrix_world)
        proxy_co = _positions(proxy_mesh) @ to_world[:3, :3].T + to_world[:3, 3]
        normal_matrix = np.linalg.inv(to_world[:3, :3]).T
        proxy_normals = _normalized(_corner_normals(proxy_mesh) @ normal_matrix.T)
        tree = bvhtree.BVHTree.FromPolygons(proxy_co.tolist(), corner_vert[tris].tolist())
    finally:
        evaluated.to_mesh_clear()

    m = np.array(obj.matrix_world)
    world = points @ m[:3, :3].T + m[:3, 3]
    result = np.zeros_like(points)
    for i, p in enumerate(world.tolist()):
        location, normal, index, _distance = tree.find_nearest(p)
        if location is None or index is None or normal is None:
            continue
        corners = tris[index]
        a, b, c = proxy_co[corner_vert[corners]]
        weights = _barycentric(np.array(location[:]), a, b, c)
        result[i] = weights @ proxy_normals[corners]
    # World normals back into obj's space (normals take the inverse transpose).
    return _normalized(result @ m[:3, :3])


def _geometric_vertex_normals(mesh: bpy.types.Mesh) -> Array:
    """Angle-weighted normals of the rest shape's faces at each vertex; zero for loose ones.
    Not ``mesh.vertex_normals``: once custom normals are set, it reports those."""
    normals = np.zeros((len(mesh.vertices), 3), dtype=np.float64)
    if len(mesh.loops) > 0:
        normals[_corner_verts(mesh)] = _smooth_corner_normals(mesh)
    return normals


def _centre_of_curvature(co: Array, normals: Array, weights: Array) -> Array:
    """The point nearest every vertex's normal line (weighted least squares): the centre of a
    sphere, the middle of a head behind a face shell. A bounding box or centroid would sit in
    the shell itself and turn its sides' normals backward."""
    projectors = np.eye(3)[None, :, :] - normals[:, :, None] * normals[:, None, :]
    system = (weights[:, None, None] * projectors).sum(axis=0)
    rhs = (weights[:, None, None] * projectors @ co[:, :, None]).sum(axis=0)[:, 0]
    eigenvalues = np.linalg.eigvalsh(system)
    if eigenvalues[0] <= 1e-6 * max(float(eigenvalues[-1]), 1e-30):
        raise ValueError("the masked vertices' normals are (nearly) parallel, so they do not point to "
                         "a centre; pass center (and radii)")
    return np.linalg.solve(system, rhs)


def _cylinder_axis(normals: Array, weights: Array) -> Array:
    """The direction the normals are most nearly square to (the least eigenvector of their
    weighted scatter): a cylinder's axis, whatever its length against its width."""
    scatter = (weights[:, None, None] * normals[:, :, None] * normals[:, None, :]).sum(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(scatter)
    if eigenvalues[1] <= 1e-6 * max(float(eigenvalues[-1]), 1e-30):
        raise ValueError("the masked vertices' normals all lie along one line, so no cylinder fits them; "
                         "pass center and axis")
    return eigenvectors[:, 0]


def _cylinder_centre(co: Array, normals: Array, weights: Array, axis: Array) -> Array:
    """The point on the cylinder's axis nearest every vertex's normal line (weighted least squares
    across the axis), level along it with the vertices' weighted mean."""
    across = np.eye(3) - np.outer(axis, axis)
    flat = normals @ across
    lengths = np.linalg.norm(flat, axis=1)
    usable = lengths > 1e-6
    if not usable.any():
        raise ValueError("the masked vertices' normals all run along the axis; pass center")
    flat = flat[usable] / lengths[usable, None]
    w = weights[usable]
    projectors = across[None, :, :] - flat[:, :, None] * flat[:, None, :]
    total = float(w.sum())
    system = (w[:, None, None] * projectors).sum(axis=0) + total * np.outer(axis, axis)
    mean = (weights[:, None] * co).sum(axis=0) / float(weights.sum())
    rhs = (w[:, None, None] * projectors @ (co[usable] @ across)[:, :, None]).sum(axis=0)[:, 0] \
        + total * axis * float(mean @ axis)
    eigenvalues = np.linalg.eigvalsh(system)
    if eigenvalues[0] <= 1e-6 * max(float(eigenvalues[-1]), 1e-30):
        raise ValueError("the masked vertices' normals are (nearly) parallel, so they do not point to "
                         "an axis; pass center and axis")
    return np.linalg.solve(system, rhs)


def _semi_axes(co: Array, centre: Array, weights: Array) -> Array:
    """Semi-axes of the axis-aligned ellipsoid about ``centre`` that best fits the vertices
    (weighted least squares on (x/a)^2 + (y/b)^2 + (z/c)^2 = 1). An axis the vertices cannot
    fix (a saddle or a cylinder along it) takes their mean distance from the centre, and every
    axis stays within 1/4 to 4 times that (a shallow patch barely constrains its depth)."""
    d = co - centre
    root = np.sqrt(weights)
    coefficients, *_ = np.linalg.lstsq(root[:, None] * d**2, root, rcond=None)
    mean = float((weights * np.linalg.norm(d, axis=1)).sum() / weights.sum())
    if mean <= 0.0:
        raise ValueError("the masked vertices all sit at the centre; pass radii")
    axes = np.array([1.0 / math.sqrt(k) if k > 0.0 else mean for k in coefficients])
    return np.clip(axes, 0.25 * mean, 4.0 * mean)


def _barycentric(p: Array, a: Array, b: Array, c: Array) -> Array:
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) < 1e-30:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    return np.clip(np.array([1.0 - v - w, v, w]), 0.0, 1.0)


def from_proxy(
    obj: bpy.types.Object,
    proxy: str = "ELLIPSOID",
    *,
    proxy_object: bpy.types.Object | None = None,
    center: Point | None = None,
    radii: Point | None = None,
    mask_group: str | None = None,
    strength: float = 1.0,
    axis: Point | None = None,
) -> int:
    """
    Set custom normals from a simple proxy shape, for soft, clean cel shading (an ellipsoid over
    a face: the shadow line moves smoothly instead of following every bump).

    Each corner's normal turns toward the proxy's normal at the corner's vertex, along the arc,
    by the vertex's weight in ``mask_group`` times ``strength``; weight 0 keeps the current
    normal.

    :param proxy: "ELLIPSOID" (normals of the ellipsoid ``center``/``radii``), "SPHERE" (pointing
        away from ``center``), "CYLINDER" (pointing straight away from the line through ``center``
        along ``axis``: a sleeve, a limb, a strand of hair) or "OBJECT" (the normal of
        ``proxy_object``'s surface at the nearest point, with its own smooth or flat shading,
        interpolated).
    :param center: Proxy centre in object space; default the point nearest the masked vertices'
        normal lines (their centre of curvature: inside a head for a face mask). For a CYLINDER,
        a point on its axis; default the one nearest those lines, level with the masked vertices'
        weighted mean.
    :param radii: Ellipsoid semi-axes along the object's axes; default the least-squares fit
        to the masked vertices about the centre (an axis they cannot fix takes their mean
        distance from it).
    :param mask_group: Vertex group weighting the effect; None for all vertices.
    :param strength: 0-1, scales every weight.
    :param axis: The CYLINDER's direction in object space (any length but 0); default the
        direction the masked vertices' normals are most nearly square to. Only with CYLINDER.
    :return: How many corners turned (weight times strength above 0, and a proxy normal there:
        the centre of a sphere or ellipsoid, or the axis of a cylinder, has none).
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For an unknown proxy, a missing ``proxy_object`` or group, radii that are
        not positive, an axis of length 0 or one given without CYLINDER, a strength outside 0-1,
        an object or proxy in Edit mode, or (without ``center``) masked vertices too flat to have a
        centre.
    """
    mesh = _mesh(obj)
    if proxy not in PROXIES:
        raise ValueError(f"unknown proxy {proxy!r}; use one of {', '.join(PROXIES)}")
    if (proxy == "OBJECT") != (proxy_object is not None):
        raise ValueError('pass proxy_object with proxy="OBJECT" (and only then)')
    if proxy_object is not None and proxy_object == obj:
        raise ValueError("an object cannot be its own proxy")
    if proxy_object is not None and proxy_object.mode == 'EDIT':
        raise ValueError(f"the proxy {proxy_object.name!r} is in Edit mode, whose changes live in a "
                         "separate copy; switch to Object mode first")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be between 0 and 1, not {strength}")
    if center is not None and not all(finite(as_float(c)) for c in center):
        raise ValueError(f"center must be finite numbers, not {tuple(center)}")
    if radii is not None and not all(finite(r) and r > 0.0 for r in (as_float(r) for r in radii)):
        raise ValueError(f"radii must be positive, finite numbers, not {tuple(radii)}")
    direction = None
    if axis is not None:
        if proxy != "CYLINDER":
            raise ValueError(f'axis is a cylinder\'s: pass it with proxy="CYLINDER", not {proxy!r}')
        direction = np.array([as_float(a) for a in axis], dtype=np.float64)
        length = float(np.linalg.norm(direction)) if len(direction) == 3 and all(finite(a) for a in direction) else 0.0
        if length <= 1e-12:
            raise ValueError(f"axis must be 3 finite numbers, not all 0, not {tuple(axis)}")
        direction /= length

    weights = (_group_weights(obj, mesh, mask_group) if mask_group is not None
               else np.ones(len(mesh.vertices))) * strength
    co = _rest_positions(mesh)
    verts = _corner_verts(mesh)
    t = weights[verts]
    changed = t > 0.0
    if not changed.any():
        return 0

    selected = weights > 0.0
    if proxy == "OBJECT":
        assert proxy_object is not None
        target_at_vertex = np.zeros_like(co)
        used = np.unique(verts[changed])
        target_at_vertex[used] = _proxy_object_normals(obj, proxy_object, co[used])
    else:
        # Both fits use the masked vertices on faces (loose ones have no surface normal).
        surface = _geometric_vertex_normals(mesh)
        fit = selected & (np.linalg.norm(surface, axis=1) > 0.5)
        if (center is None or (proxy == "ELLIPSOID" and radii is None)
                or (proxy == "CYLINDER" and direction is None)) and not fit.any():
            raise ValueError("no masked vertex lies on a face, so there is no surface to fit; "
                             "pass center (and radii, or axis)")
        given = np.array([float(c) for c in center], dtype=np.float64) if center is not None else None
        if proxy == "CYLINDER":
            if direction is None:
                direction = _cylinder_axis(surface[fit], weights[fit])
            centre = given if given is not None else _cylinder_centre(co[fit], surface[fit], weights[fit], direction)
            offset = co - centre
            target_at_vertex = _normalized(offset - np.outer(offset @ direction, direction))
        else:
            centre = given if given is not None else _centre_of_curvature(co[fit], surface[fit], weights[fit])
            if proxy == "SPHERE":
                target_at_vertex = _normalized(co - centre)
            else:
                axes = (np.array([float(r) for r in radii], dtype=np.float64) if radii is not None else
                        _semi_axes(co[fit], centre, weights[fit]))
                target_at_vertex = _normalized((co - centre) / axes**2)

    current = _corner_normals(mesh)
    target = target_at_vertex[verts]
    usable = changed & (np.linalg.norm(target, axis=1) > 0.5)  # the centre (or axis) itself has no direction
    result = current.copy()
    result[usable] = _slerp(current[usable], target[usable], t[usable])
    _set_custom_normals(mesh, result)
    return int(usable.sum())


def transfer(
    source_obj: bpy.types.Object,
    target_obj: bpy.types.Object,
    *,
    mask_group: str | None = None,
    mix: float = 1.0,
) -> None:
    """
    Copy custom normals from another object's surface onto ``target_obj`` (a Data Transfer of
    custom normals, nearest face interpolated, in world space), without leaving a modifier.

    Use a smooth, simple source (a sculpted face proxy, a smoothed copy) to clean up shading on
    a detailed mesh. The target is measured in its rest shape (its basis key), whatever its
    shape key values; the source as it is evaluated now.

    :param mask_group: Vertex group of the target weighting the transfer; None for all.
    :param mix: 0-1, how far toward the source's normals.
    :raises TypeError: If either object is not a mesh object.
    :raises ValueError: For a missing group, a mix outside 0-1, the same object twice or an
        object in Edit mode.
    """
    mesh = _mesh(target_obj, "the target")
    _mesh(source_obj, "the source")
    if source_obj == target_obj:
        raise ValueError("the source and the target are the same object")
    if not 0.0 <= mix <= 1.0:
        raise ValueError(f"mix must be between 0 and 1, not {mix}")
    if mask_group is not None and target_obj.vertex_groups.get(mask_group) is None:
        names = ", ".join(g.name for g in target_obj.vertex_groups) or "none"
        raise ValueError(f"{target_obj.name!r} has no vertex group {mask_group!r} (groups: {names})")

    # A temporary object sharing the target's mesh carries the modifier, so the target's own
    # modifiers stay out of it and nothing is left behind.
    temp = bpy.data.objects.new(_TEMP_NAME, mesh)
    try:
        bpy.context.scene.collection.objects.link(temp)
        temp.matrix_world = target_obj.matrix_world.copy()
        # The rest shape only: normals from a posed shape would be wrong at rest.
        temp.show_only_shape_key = True
        temp.active_shape_key_index = 0
        modifier = temp.modifiers.new("transfer", 'DATA_TRANSFER')
        assert isinstance(modifier, bpy.types.DataTransferModifier)
        modifier.object = source_obj
        modifier.use_object_transform = True
        modifier.use_loop_data = True
        modifier.data_types_loops = {'CUSTOM_NORMAL'}
        modifier.loop_mapping = 'POLYINTERP_NEAREST'
        modifier.mix_mode = 'REPLACE'
        modifier.mix_factor = mix
        if mask_group is not None:
            modifier.vertex_group = mask_group
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        evaluated = temp.evaluated_get(depsgraph)
        result = evaluated.to_mesh()
        assert result is not None
        try:
            if len(result.loops) != len(mesh.loops):
                raise RuntimeError("the transfer changed the corner count")
            normals = _corner_normals(result)
        finally:
            evaluated.to_mesh_clear()
    finally:
        bpy.data.objects.remove(temp)
    _set_custom_normals(mesh, normals)


# -----------------------------------------------------------------------------
# Outline normals and masks


def _smooth_corner_normals(mesh: bpy.types.Mesh) -> Array:
    """Per corner: the angle-weighted average of the face normals around its position (corners
    of split vertices at the same place share it)."""
    co = _rest_positions(mesh)
    verts = _corner_verts(mesh)
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", sizes)

    face = np.repeat(np.arange(len(starts)), sizes)
    offset = np.arange(len(verts)) - starts[face]
    following = starts[face] + (offset + 1) % sizes[face]
    preceding = starts[face] + (offset - 1) % sizes[face]
    # Face normals of the rest shape (Newell's method: right for n-gons that are not flat).
    face_normals = np.zeros((len(starts), 3))
    np.add.at(face_normals, face, np.cross(co[verts], co[verts[following]]))
    face_normals = _normalized(face_normals)
    d1 = co[verts[following]] - co[verts]
    d2 = co[verts[preceding]] - co[verts]
    cos = (_normalized(d1) * _normalized(d2)).sum(axis=1)
    # A corner on a zero-length edge has no angle: it adds nothing.
    real = (np.linalg.norm(d1, axis=1) > 1e-12) & (np.linalg.norm(d2, axis=1) > 1e-12)
    angle = np.where(real, np.arccos(np.clip(cos, -1.0, 1.0)), 0.0)

    size = float(np.linalg.norm(co.max(axis=0) - co.min(axis=0))) or 1.0
    _keys, place = np.unique(np.round(co / (1e-6 * size)), axis=0, return_inverse=True)
    place = place.reshape(-1)
    total = np.zeros((int(place.max()) + 1, 3))
    np.add.at(total, place[verts], angle[:, None] * face_normals[face])
    return _normalized(total[place[verts]])


def _tangent_frames(mesh: bpy.types.Mesh, uv_map: str) -> tuple[Array, Array, Array]:
    try:
        mesh.calc_tangents(uvmap=uv_map)
    except RuntimeError as ex:
        raise ValueError(f"cannot compute tangents of {mesh.name!r} ({ex}); triangulate n-gons or "
                         'use encoding="OBJECT"') from ex
    try:
        count = len(mesh.loops)
        frames = []
        for attribute in ("tangent", "bitangent", "normal"):
            values = np.zeros(count * 3, dtype=np.float64)
            mesh.loops.foreach_get(attribute, values)
            frames.append(values.reshape(-1, 3))
    finally:
        mesh.free_tangents()
    return frames[0], frames[1], frames[2]


def _attribute(mesh: bpy.types.Mesh, name: str) -> bpy.types.Attribute | None:
    # Not attributes.get(): fake-bpy-module types it as returning only the default.
    return next((a for a in mesh.attributes if a.name == name), None)


def _color_attribute(mesh: bpy.types.Mesh, name: str) -> bpy.types.FloatColorAttribute | bpy.types.ByteColorAttribute:
    """The colour attribute ``name`` (corner or point domain), made as a float corner one
    (black, alpha 1) when missing. A new one does not become the mesh's active or render colour
    (shader data is not a vertex colour to show or export as COLOR_0)."""
    attribute = _attribute(mesh, name)
    if attribute is None:
        colors = mesh.color_attributes
        active, default = colors.active_color_name, colors.default_color_name
        made = colors.new(name, 'FLOAT_COLOR', 'CORNER')
        colors.active_color_name = active
        colors.default_color_name = default
        assert isinstance(made, bpy.types.FloatColorAttribute)
        black = np.zeros((len(made.data), 4))
        black[:, 3] = 1.0
        made.data.foreach_set("color", black.reshape(-1))
        return made
    if not isinstance(attribute, bpy.types.FloatColorAttribute | bpy.types.ByteColorAttribute) or \
            attribute.domain not in {'CORNER', 'POINT'}:
        raise ValueError(f"{mesh.name!r} already has an attribute {name!r} that is not a corner or point "
                         f"colour ({attribute.data_type} on {attribute.domain})")
    return attribute


def _uv_layer(mesh: bpy.types.Mesh, name: str) -> bpy.types.MeshUVLoopLayer:
    # A new map becomes the active and render one only on a mesh without any (Blender's rule).
    layer = mesh.uv_layers.get(name)
    if layer is None:
        layer = mesh.uv_layers.new(name=name, do_init=False)
        if layer is None:
            raise ValueError(f"{mesh.name!r} cannot take another UV map (at most 8)")
    return layer


def smooth_normals_to_attribute(
    obj: bpy.types.Object,
    *,
    name: str = "OutlineNormal",
    encoding: str = "TANGENT",
    target: str = "COLOR",
    uv_map: str | None = None,
    for_unreal: bool = True,
) -> str:
    """
    Store smooth normals for inverted-hull outlines: per corner, the angle-weighted average of
    the face normals around its position, shared by split vertices (hard edges, UV seams), so
    the outline shell does not tear where the shading normals split.

    :param encoding: "TANGENT" (in each corner's tangent frame from ``uv_map``: x along the
        tangent, y the bitangent, z the normal; survives skinning) or "OBJECT" (object space).
    :param target: "COLOR": a float colour attribute ``name`` on corners, rgb = n * 0.5 + 0.5
        (an existing alpha is kept, e.g. an outline width from ``paint_attribute``). "UV": raw
        xy in the UV map ``<name>_XY`` and z in the u of ``<name>_Z``.
    :param uv_map: UV map for the tangents; default the active one.
    :param for_unreal: With target "UV", store v as 1 - v, which Unreal's import flips back.
    :return: The attribute or (with "UV") the xy UV map's name.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For unknown options, a missing UV map, n-gons with "TANGENT", an
        attribute of that name with another type, or no room for two more UV maps (at most 8).
    """
    mesh = _mesh(obj)
    if encoding not in _ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}; use one of {', '.join(_ENCODINGS)}")
    if target not in _TARGETS:
        raise ValueError(f"unknown target {target!r}; use one of {', '.join(_TARGETS)}")
    if uv_map is not None and mesh.uv_layers.get(uv_map) is None:
        raise ValueError(f"{mesh.name!r} has no UV map {uv_map!r}")
    if len(mesh.loops) == 0:
        raise ValueError(f"{mesh.name!r} has no faces")

    smooth = _smooth_corner_normals(mesh)
    if encoding == "TANGENT":
        active = mesh.uv_layers.active
        tangent_map = uv_map if uv_map is not None else (active.name if active is not None else None)
        if tangent_map is None:
            raise ValueError(f'{mesh.name!r} has no UV map for tangents; add one or use encoding="OBJECT"')
        tangent, bitangent, normal = _tangent_frames(mesh, tangent_map)
        values = np.stack([(smooth * tangent).sum(axis=1), (smooth * bitangent).sum(axis=1),
                           (smooth * normal).sum(axis=1)], axis=1)
    else:
        values = smooth

    if target == "COLOR":
        attribute = _attribute(mesh, name)
        if attribute is not None and (attribute.domain != 'CORNER' or attribute.data_type != 'FLOAT_COLOR'):
            raise ValueError(f"{mesh.name!r} already has an attribute {name!r} that is not a float corner colour")
        color = _color_attribute(mesh, name)
        rgba = np.zeros(len(color.data) * 4, dtype=np.float64)
        color.data.foreach_get("color", rgba)
        rgba = rgba.reshape(-1, 4)
        rgba[:, :3] = values * 0.5 + 0.5
        color.data.foreach_set("color", rgba.reshape(-1))
        mesh.update()
        return name

    xy = values[:, :2].copy()
    z = np.zeros((len(values), 2))
    z[:, 0] = values[:, 2]
    if for_unreal:
        xy[:, 1] = 1.0 - xy[:, 1]
        z[:, 1] = 1.0 - z[:, 1]
    names = (f"{name}_XY", f"{name}_Z")
    missing = sum(1 for n in names if mesh.uv_layers.get(n) is None)
    if len(mesh.uv_layers) + missing > 8:
        raise ValueError(f"{mesh.name!r} has {len(mesh.uv_layers)} UV maps and cannot take {missing} more "
                         "(at most 8)")
    # Both layers first: adding the second may reallocate the first's data.
    _ = _uv_layer(mesh, f"{name}_XY")
    _ = _uv_layer(mesh, f"{name}_Z")
    mesh.uv_layers[f"{name}_XY"].uv.foreach_set("vector", xy.reshape(-1))
    mesh.uv_layers[f"{name}_Z"].uv.foreach_set("vector", z.reshape(-1))
    mesh.update()
    return f"{name}_XY"


def paint_attribute(
    obj: bpy.types.Object,
    name: str,
    values: Mapping[str, float],
    *,
    channel: str = "A",
    default: float = 1.0,
) -> None:
    """
    Paint one channel of a colour attribute from vertex groups: each vertex takes the value of
    the group it has the highest weight in, blended toward ``default`` by (1 - that weight);
    vertices in none of the groups get ``default``. The other channels are kept.

    For shader masks (outline width in alpha, shadow bias, specular masks). The attribute is
    made (a float colour on corners, black with alpha 1) when missing; values are linear.

    :param values: Vertex group name -> channel value.
    :param channel: "R", "G", "B" or "A".
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For a missing group, a bad channel or an attribute of that name that is
        not a corner or point colour.
    """
    mesh = _mesh(obj)
    if channel not in _CHANNELS or len(channel) != 1:
        raise ValueError(f"channel must be one of R, G, B, A, not {channel!r}")
    base = number(default, "default")
    best = np.zeros(len(mesh.vertices), dtype=np.float64)
    result = np.full(len(mesh.vertices), base, dtype=np.float64)
    for group, value in values.items():
        weights = _group_weights(obj, mesh, group)
        wins = weights > best
        result[wins] = default + weights[wins] * (float(value) - default)
        best[wins] = weights[wins]

    attribute = _color_attribute(mesh, name)
    rgba = np.zeros(len(attribute.data) * 4, dtype=np.float64)
    attribute.data.foreach_get("color", rgba)
    rgba = rgba.reshape(-1, 4)
    rgba[:, _CHANNELS.index(channel)] = result[_corner_verts(mesh)] if attribute.domain == 'CORNER' else result
    attribute.data.foreach_set("color", rgba.reshape(-1))
    mesh.update()
