# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The meshes of ``rivers.carve``'s waters: one surface for the rivers and lakes together, a sheet
for each waterfall with mist at its foot, and the sea; and the shaders they wear.
"""

from __future__ import annotations

from collections.abc import Sequence

import bpy
import numpy as np
import numpy.typing as npt

from ..terrain import Heightfield, _bilinear  # pyright: ignore[reportPrivateUsage]
from ._make import Nodes, add_object, grid_faces, grid_mesh, make_mesh, material
from .rivers import Fall, Waters
from .seasons import WARMTH, weather

__all__ = (
    "SEA_OF",
    "build",
    "fall_material",
    "sea_mesh",
    "water_material",
)

Floats = npt.NDArray[np.float64]

#: Water's colours: over a shallow bed, over a deep one, and churned white.
_SHALLOW, _DEEP, _WHITE = (0.09, 0.26, 0.24), (0.006, 0.045, 0.075), (0.82, 0.88, 0.9)
#: The property of a sea's object: how high it stands over the land's own height 0.
SEA_OF = "agent_sea"


def water_material(name: str = "Water", origin: Sequence[float] = (0.0, 0.0)) -> bpy.types.Material:
    """
    Running water. It reads the mesh's attributes: ``water_depth`` (metres: clear at the edge, dark
    where deep, with a line of foam along the shore), ``foam`` (0 to 1) and ``flow`` (which way it
    runs: the ripples and the foam drift along it as the scene's frames go by), and ``warmth``: where
    the winter is hard (``seasons``) it freezes.
    """
    made, nodes, shader = material(name, (0.03, 0.14, 0.17), 0.06)
    depth = nodes.attribute("water_depth", "Fac")
    flow = nodes.attribute("flow", "Vector")
    place = nodes.place(origin)
    time = nodes.math('MULTIPLY', nodes.seconds(), 0.5)
    # Two copies of each pattern, each carried off by the flow and brought back while the other shows.
    ripples: list[object] = []
    patches: list[object] = []
    for shift in (0.0, 0.5):
        phase = nodes.math('FRACT', nodes.math('ADD', time, shift))
        moved = nodes.vector('SUBTRACT', place, nodes.vector('SCALE', flow, scale=nodes.math('MULTIPLY', phase, 3.0)))
        moved = nodes.vector('ADD', moved, (17.0 * shift, 5.0 * shift, 0.0))
        ripples.append(nodes.noise(moved, 0.9, 4.0))
        patches.append(nodes.noise(moved, 0.55, 6.0, Roughness=0.7))
    share = nodes.math('ABSOLUTE', nodes.math('SUBTRACT', nodes.math('MULTIPLY', nodes.math('FRACT', time), 2.0), 1.0))

    def blended(pair: list[object]) -> object:
        return nodes.math('ADD', nodes.math('MULTIPLY', pair[0], nodes.math('SUBTRACT', 1.0, share)),
                          nodes.math('MULTIPLY', pair[1], share))

    churned = nodes.attribute("foam", "Fac")
    shore = nodes.ramp(depth, 0.0, 0.18, 0.55, 0.0)
    amount = nodes.math('MAXIMUM', churned, shore)
    level = nodes.math('SUBTRACT', 0.82, nodes.math('MULTIPLY', amount, 0.62))
    white = nodes.math('MULTIPLY', nodes.add(
        "ShaderNodeMapRange", {"Value": blended(patches), "From Min": level,
                               "From Max": nodes.math('ADD', level, 0.16)}).outputs["Result"],
                       nodes.ramp(amount, 0.0, 0.12))
    body = nodes.mix(nodes.ramp(depth, 0.0, 2.5), (*_SHALLOW, 1.0), (*_DEEP, 1.0))
    color = nodes.mix(white, body, (*_WHITE, 1.0))
    alpha = nodes.math('MAXIMUM', nodes.ramp(depth, 0.0, 1.2, 0.35, 0.97), white)
    ice = weather(nodes)["Ice"]
    cracks = nodes.noise(place, 0.35, 6.0, Roughness=0.6)
    color = nodes.mix(ice, color, nodes.mix(nodes.ramp(cracks, 0.4, 0.62), (0.42, 0.55, 0.62, 1.0), (0.78, 0.83, 0.88, 1.0)))
    alpha = nodes.math('MAXIMUM', alpha, ice)
    still = nodes.math('SUBTRACT', 1.0, nodes.math('MULTIPLY', ice, 0.85))
    bump = nodes.add("ShaderNodeBump", {"Height": blended(ripples), "Strength": nodes.math('MULTIPLY', still, 0.12),
                                        "Distance": 0.35})
    rough = nodes.math('ADD', nodes.math('ADD', 0.05, nodes.math('MULTIPLY', white, 0.6)), nodes.math('MULTIPLY', ice, 0.35))
    links = nodes.tree.links
    for value, socket in ((color, "Base Color"), (alpha, "Alpha"), (bump.outputs[0], "Normal"),
                          (rough, "Roughness")):
        _ = links.new(value, shader.inputs[socket])
    shader.inputs["IOR"].default_value = 1.33
    return made


def fall_material(name: str = "Waterfall") -> bpy.types.Material:
    """Falling water: white strands drawn out down the sheet (UVs in metres, v down the fall), torn
    toward its edges and its foot, racing down as the scene's frames go by."""
    made, nodes, shader = material(name, _WHITE, 0.35)
    uv = nodes.add("ShaderNodeSeparateXYZ", {"Vector": nodes.add("ShaderNodeTexCoord").outputs["UV"]})
    down = nodes.math('SUBTRACT', uv.outputs[1], nodes.math('MULTIPLY', nodes.seconds(), 7.0))

    def strands(across: float, along: float, detail: float) -> object:
        place = nodes.add("ShaderNodeCombineXYZ", {0: nodes.math('MULTIPLY', uv.outputs[0], across),
                                                   1: nodes.math('MULTIPLY', down, along)}).outputs[0]
        return nodes.noise(place, 1.0, detail, Roughness=0.65)

    broad, fine = strands(1.3, 0.09, 3.0), strands(5.0, 0.35, 5.0)
    thick = nodes.math('ADD', nodes.math('MULTIPLY', broad, 0.6), nodes.math('MULTIPLY', fine, 0.4))
    torn = nodes.attribute("torn", "Fac")
    low = nodes.math('ADD', 0.3, nodes.math('MULTIPLY', torn, 0.3))
    alpha = nodes.add("ShaderNodeMapRange", {"Value": thick, "From Min": low,
                                             "From Max": nodes.math('ADD', low, 0.18)}).outputs["Result"]
    color = nodes.mix(nodes.ramp(thick, 0.38, 0.62), (0.32, 0.5, 0.55, 1.0), (*_WHITE, 1.0))
    links = nodes.tree.links
    _ = links.new(color, shader.inputs["Base Color"])
    _ = links.new(alpha, shader.inputs["Alpha"])
    _ = links.new(nodes.add("ShaderNodeBump", {"Height": thick, "Strength": 0.5, "Distance": 0.3}).outputs[0],
                  shader.inputs["Normal"])
    return made


def _mist_material(name: str) -> bpy.types.Material:
    """Spray hanging in the air: dense in the middle of its box, gone at its sides."""
    made = bpy.data.materials.new(name)
    made.diffuse_color = (*_WHITE, 0.2)
    tree = made.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)
    place = nodes.add("ShaderNodeTexCoord").outputs["Object"]
    near = nodes.ramp(nodes.add("ShaderNodeVectorMath", {0: place}, operation='LENGTH').outputs["Value"], 0.25, 1.0, 1.0,
                      0.0)
    risen = nodes.vector('ADD', place, nodes.add("ShaderNodeCombineXYZ", {2: nodes.math('MULTIPLY', nodes.seconds(), -0.25)}
                                                 ).outputs[0])
    puffs = nodes.ramp(nodes.noise(risen, 2.2, 4.0), 0.35, 0.75)
    density = nodes.math('MULTIPLY', nodes.math('MULTIPLY', near, puffs), nodes.attribute("density", "Fac"))
    volume = nodes.add("ShaderNodeVolumePrincipled", {"Color": (0.95, 0.97, 1.0, 1.0), "Density": density,
                                                      "Anisotropy": 0.3})
    _ = nodes.add("ShaderNodeOutputMaterial", {"Volume": volume.outputs[0]})
    return made


def _surface(name: str, waters: Waters, hf: Heightfield, warmth: npt.NDArray[np.float32]) -> bpy.types.Mesh | None:
    """The rivers and lakes as one mesh on the field's grid, open where a fall breaks it."""
    level = waters.level.astype(np.float64)
    corners = np.stack((level[:-1, :-1], level[:-1, 1:], level[1:, 1:], level[1:, :-1]))
    kept = np.isfinite(corners).all(axis=0)
    # Only quads some water shows in, not those wholly under a bank.
    wet = waters.depth > 0.0
    kept &= wet[:-1, :-1] | wet[:-1, 1:] | wet[1:, 1:] | wet[1:, :-1]
    if waters.falls:
        gap = 0.4 * min(fall.drop for fall in waters.falls)
        with np.errstate(invalid="ignore"):
            kept &= np.ptp(np.nan_to_num(corners, nan=0.0), axis=0) < max(gap, 0.6 * hf.cell_size)
    if not kept.any():
        return None
    x = (np.arange(hf.width) - 0.5 * (hf.width - 1)) * hf.cell_size
    y = (np.arange(hf.height) - 0.5 * (hf.height - 1)) * hf.cell_size
    flow = np.concatenate((waters.flow, np.zeros((*level.shape, 1), dtype=np.float32)), axis=2)
    return grid_mesh(name, kept, x, y, np.nan_to_num(level), {
        "water_depth": np.nan_to_num(level - hf.data), "foam": waters.foam, "flow": flow, WARMTH: warmth})


def _sheet(fall: Fall, cell: float, seed: int) -> tuple[Floats, npt.NDArray[np.int32], Floats, Floats]:
    """One waterfall's vertices, quads, UVs (metres) and how torn it is at each vertex."""
    rng = np.random.default_rng((seed, 77))
    top, foot, ahead = np.array(fall.top), np.array(fall.foot), np.array((*fall.direction, 0.0))
    side = np.array((-ahead[1], ahead[0], 0.0))
    reach = float(np.linalg.norm(foot[:2] - top[:2]))
    back = 1.3 * cell
    columns = max(9, min(64, round(fall.width / 0.35) | 1))
    steps = max(12, min(96, round(fall.drop / 0.5)))
    # Along the river to the lip, then the arc of thrown water, to a little under the pool.
    t = np.linspace(0.0, 1.03, steps)
    out = np.concatenate((np.linspace(-back, 0.0, 4)[:-1], reach * t))
    drop = np.concatenate((np.zeros(3), fall.drop * t * t))
    lift = np.concatenate((np.array((0.0, 0.01, 0.03)), np.full(steps, 0.03)))
    along = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(out), np.diff(drop)))))
    fallen = np.clip(drop / fall.drop, 0.0, 1.0)
    u = np.linspace(-1.0, 1.0, columns)
    # Strands of their own: some thrown further out than others, the more the further they fell.
    strand = np.convolve(rng.normal(0.0, 1.0, columns + 4), np.ones(5) / 5.0, mode="valid")
    thrown = 0.12 * reach * strand[None, :] * fallen[:, None]
    half = 0.5 * fall.width * (1.04 - 0.14 * np.sqrt(fallen))
    wander = 0.06 * fall.width * np.convolve(rng.normal(0.0, 1.0, len(out) + 8), np.ones(9) / 9.0, mode="valid")
    positions = (top[None, None, :] + (out[:, None] + thrown)[..., None] * ahead
                 + (u[None, :] * half[:, None] + (wander * fallen)[:, None])[..., None] * side)
    positions[..., 2] += (lift - drop)[:, None] + 0.05 * fall.width * (1.0 - u[None, :] ** 2) * np.minimum(
        fallen * 6.0, 1.0)[:, None] * 0.3
    rows = len(out)
    uvs = np.stack((np.broadcast_to(u[None, :] * 0.5 * fall.width, (rows, columns)),
                    np.broadcast_to(along[:, None], (rows, columns))), axis=-1)
    torn = np.clip(np.abs(u[None, :]) ** 4 * 0.9 + 0.7 * fallen[:, None] ** 2, 0.0, 1.0)
    torn = np.broadcast_to(torn, (rows, columns)).copy()
    torn[0] = 1.0  # it grows out of the river's surface
    return positions.reshape(-1, 3), grid_faces(rows, columns), uvs.reshape(-1, 2), torn.ravel()


def _falls(name: str, waters: Waters, cell: float, seed: int) -> bpy.types.Mesh:
    """Every fall's sheet in one mesh."""
    pieces = [_sheet(fall, cell, seed + i) for i, fall in enumerate(waters.falls)]
    starts = np.cumsum([0, *(len(p[0]) for p in pieces)])
    return make_mesh(name, np.concatenate([p[0] for p in pieces]),
                     np.concatenate([p[1] + start for p, start in zip(pieces, starts, strict=False)]),
                     uvs=np.concatenate([p[2] for p in pieces]),
                     attributes={"torn": np.concatenate([p[3] for p in pieces])})


def _mist(name: str, fall: Fall, collection: bpy.types.Collection, look: bpy.types.Material) -> bpy.types.Object:
    """Spray over the foot of a fall: a box the volume shader fills."""
    corners = np.array([(x, y, z) for z in (-1.0, 1.0) for y in (-1.0, 1.0) for x in (-1.0, 1.0)])
    faces = np.array(((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)))
    size = fall.width * 0.9 + 0.12 * fall.drop
    # Its share of light stopped is the same at any size.
    mesh = make_mesh(name, corners, faces, attributes={"density": np.full(8, 0.9 / size)}, smooth=False)
    obj = add_object(name, mesh, collection, materials=(look,))
    obj.location = (fall.foot[0], fall.foot[1], fall.foot[2] + 0.25 * size)
    obj.scale = (size, size, max(0.5 * size, 0.3 * fall.drop))
    obj.display_type = 'WIRE'
    return obj


def build(waters: Waters, hf: Heightfield, collection: bpy.types.Collection, *, name: str = "Landscape",
          mist: bool = True, warmth: npt.NDArray[np.float32] | None = None, origin: Sequence[float] = (0.0, 0.0),
          seed: int = 0) -> list[bpy.types.Object]:
    """
    The waters' objects, in ``collection``: ``<name> Water`` (rivers and lakes), ``<name>
    Waterfalls`` with a ``<name> Mist`` each, and ``<name> Sea``, those there are.

    :param hf: The field ``rivers.carve`` returned with them.
    :param mist: Hang spray over the foot of each fall.
    :param warmth: Each cell's mean temperature (``biomes.Cover.temperature``), for its ice; by default 10 degrees.
    :param origin: Where the ripples have the land's middle, for them to go on from the water beside it.
    """
    made: list[bpy.types.Object] = []
    look: bpy.types.Material | None = None
    mesh = _surface(f"{name} Water", waters, hf, np.full(hf.data.shape, 10.0, np.float32) if warmth is None else warmth)
    if mesh is not None:
        look = water_material(f"{name} Water", origin)
        made.append(add_object(mesh.name, mesh, collection, part="water", materials=(look,)))
    if waters.falls:
        mesh = _falls(f"{name} Waterfalls", waters, hf.cell_size, seed)
        falls = add_object(mesh.name, mesh, collection, part="waterfall",
                           materials=(fall_material(f"{name} Waterfall"),))
        falls["agent_falls"] = [
            {"top": list(f.top), "foot": list(f.foot), "direction": list(f.direction), "width": f.width, "drop": f.drop}
            for f in waters.falls]
        made.append(falls)
        if mist:
            spray = _mist_material(f"{name} Mist")
            made += [_mist(f"{name} Mist", fall, collection, spray) for fall in waters.falls]
    if waters.sea_level is not None:
        mesh = sea_mesh(hf, waters.sea_level, f"{name} Sea")
        sea = add_object(mesh.name, mesh, collection, part="sea",
                         materials=(look if look is not None else water_material(f"{name} Water", origin),))
        sea.location = (0.0, 0.0, waters.sea_level)
        sea[SEA_OF] = waters.sea_level
        made.append(sea)
    return made


def sea_mesh(hf: Heightfield, level: float, name: str, *, seas: Sequence[tuple[int, int]] = ((0, 0),),
             horizon: bool = True, deepest: float | None = None) -> bpy.types.Mesh:
    """
    The sea over a land, its surface at height 0.

    :param level: How high it stands, metres.
    :param seas: The lands that lie edge to edge with a sea of their own, this one among them: how many lands east and
        north of this one each is.
    :param horizon: Whether this is the one that has the sea past all of them, out to a horizon.
    :param deepest: How deep it is out there, metres; by default as deep as over this land.
    """
    # Finer over the land's own water than out past it, where it is deep from a step off the land.
    wide, deep_ = hf.extent
    inner = np.linspace(-0.5, 0.5, 65)
    reach = 12.0 * max(hf.extent)

    def lines(size: float, places: Sequence[int]) -> Floats:
        if not horizon:
            return inner * size
        found = np.unique(np.round(np.concatenate([inner + k for k in sorted(set(places))]), 9))
        ends = found[0] * size, found[-1] * size
        step = 2e-4 * size
        return np.concatenate(((ends[0] + 0.5 * size - reach, ends[0] - step), found * size, (ends[1] + step, ends[1] - 0.5 * size + reach)))

    x, y = lines(wide, [i for i, _ in seas]), lines(deep_, [j for _, j in seas])
    grid_x, grid_y = np.meshgrid(x, y)
    half = np.array((hf.width - 1, hf.height - 1)) * 0.5
    bed = _bilinear(hf.data, grid_x / hf.cell_size + half[0], grid_y / hf.cell_size + half[1])
    depth = level - bed
    # Toward an edge no other sea joins and past it the bed falls away, or its last row would run on for ever.
    away = [np.full_like(grid_x, -1.0)]
    for (i, j), far in (((-1, 0), -grid_x / wide), ((1, 0), grid_x / wide), ((0, -1), -grid_y / deep_), ((0, 1), grid_y / deep_)):
        if (i, j) not in seas:
            away.append(far)
    edge = np.max(away, axis=0)
    beyond = np.maximum(np.abs(grid_x) / wide, np.abs(grid_y) / deep_) > 0.5 + 1e-9
    deep = max(float(depth[~beyond].max()) if deepest is None else deepest, 0.02 * max(hf.extent))
    depth = np.maximum(depth, deep * np.clip((edge - 0.42) / 0.08, 0.0, 1.0) * (depth > 0.0))
    middle_x, middle_y = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
    column, row = np.meshgrid(np.rint(middle_x / wide).astype(np.int64), np.rint(middle_y / deep_).astype(np.int64))
    kept = np.ones(column.shape, dtype=np.bool_)
    for i, j in seas:
        if (i, j) != (0, 0):
            kept &= (column != i) | (row != j)
    flat = np.zeros(grid_x.shape)
    made = grid_mesh(name, kept, x, y, flat, {
        "water_depth": np.where(beyond, deep, depth), "foam": flat,
        WARMTH: np.full(grid_x.shape, 30.0),  # salt water does not freeze here
        "flow": np.broadcast_to(np.array((0.15, 0.08, 0.0)), (*grid_x.shape, 3)).copy()})
    layer = made.uv_layers.active
    if layer is not None:  # metres, whatever its size
        corners = np.empty(len(made.loops), dtype=np.int32)
        made.loops.foreach_get("vertex_index", corners)
        co = np.empty(3 * len(made.vertices), dtype=np.float32)
        made.vertices.foreach_get("co", co)
        layer.uv.foreach_set("vector", co.reshape(-1, 3)[corners, :2].ravel())
    return made
