# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Meshes and materials from arrays, for the rest of the package."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from ..parts import stamp

__all__ = (
    "LANDSCAPE",
    "PARTS",
    "Nodes",
    "add_object",
    "all_or_nothing",
    "grid_faces",
    "grid_mesh",
    "keep",
    "make_mesh",
    "material",
    "on_grid",
    "parts",
    "set_attribute",
    "shared",
)

Array = npt.NDArray[Any]

#: The property of a landscape's collection that says what it was built from, and which objects are its own.
LANDSCAPE = "agent_landscape"
#: In it, the references to those objects, and to the collections in the landscape's that are its own.
PARTS = "parts"
#: What the package makes, users before what they use.
_KINDS = ("objects", "collections", "meshes", "curves", "lights", "materials", "node_groups", "images", "worlds")


def made_since(before: set[int]) -> list[bpy.types.ID]:
    """The data-blocks that are not in ``before`` (``all_or_nothing`` gives it)."""
    return [block for kind in _KINDS for block in getattr(bpy.data, kind) if block.session_uid not in before]


@contextmanager
def all_or_nothing() -> Generator[set[int], None, None]:
    """
    Take away everything the block added to the file if it raises. Unlike a checkpoint it does not
    copy the file first, and leaves changes to what was there: make those last.

    :return: The session ids of the data-blocks there were.
    """
    before: set[int] = {block.session_uid for kind in _KINDS for block in getattr(bpy.data, kind)}
    try:
        yield before
    except BaseException:
        bpy.data.batch_remove(made_since(before))
        raise


def shared(name: str) -> bpy.types.Material | None:
    """The material of that name an earlier call made (``material``), to use again."""
    found = bpy.data.materials.get(name)
    return found if found is not None and found.library is None and TAG in found else None


#: The property that marks a material as this package's.
TAG = "agent_landscape"


def make_mesh(name: str, positions: Array, faces: Array, *, uvs: Array | None = None,
              attributes: Mapping[str, Array] | None = None, smooth: bool = True) -> bpy.types.Mesh:
    """
    A mesh of N x 3 positions and F x 3 or F x 4 vertex indices. ``uvs`` is one u, v per vertex.
    ``attributes`` are per vertex: N numbers become a float attribute, N x 3 a vector one, N x 4 a
    colour.
    """
    mesh = bpy.data.meshes.new(name)
    try:
        count, sides = faces.shape
        mesh.vertices.add(len(positions))
        mesh.vertices.foreach_set("co", positions.astype(np.float32).ravel())
        corners = faces.astype(np.int32).ravel()
        mesh.loops.add(len(corners))
        mesh.loops.foreach_set("vertex_index", corners)
        mesh.polygons.add(count)
        mesh.polygons.foreach_set("loop_start", np.arange(0, count * sides, sides, dtype=np.int32))
        mesh.update(calc_edges=True)
        if uvs is not None:
            layer = mesh.uv_layers.new(name="UVMap")
            assert layer is not None
            layer.uv.foreach_set("vector", uvs.astype(np.float32)[corners].ravel())
        for key, values in (attributes or {}).items():
            set_attribute(mesh, key, values)
        if smooth:
            mesh.shade_smooth()
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh


def set_attribute(mesh: bpy.types.Mesh, name: str, values: Array) -> None:
    """Store one value per vertex (see ``make_mesh``), over an attribute of that name."""
    old = mesh.attributes.get(name)
    if old is not None:
        mesh.attributes.remove(old)
    if values.ndim == 1:
        kind, field = 'FLOAT', "value"
    elif values.shape[1] == 3:
        kind, field = 'FLOAT_VECTOR', "vector"
    else:
        kind, field = 'FLOAT_COLOR', "color"
    attribute: Any = mesh.attributes.new(name, kind, 'POINT')
    attribute.data.foreach_set(field, values.astype(np.float32).ravel())


def on_grid(mesh: bpy.types.Mesh, width: int, height: int, cell: float, values: Array) -> Array:
    """
    A value of each vertex back on the grid the mesh was made of (``terrain.to_mesh``), as height x
    width (x channels). Vertices are found by where they are, as some may be gone (over a cave's
    mouth): their cells take the mean of those around them.
    """
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    column = np.rint(co[0::3] / cell + 0.5 * (width - 1)).astype(np.int64)
    row = np.rint(co[1::3] / cell + 0.5 * (height - 1)).astype(np.int64)
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    grid = np.zeros((height, width, *values.shape[1:]), dtype=np.float32)
    known = np.zeros((height, width), dtype=np.bool_)
    grid[row[inside], column[inside]] = values[inside]
    known[row[inside], column[inside]] = True
    if not known.any():
        raise ValueError("the mesh has no vertex on its grid")
    while not known.all():
        padded, held = (np.pad(a, [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2)) for a in (grid, known.astype(np.float32)))
        around = [(slice(1 + dy, 1 + dy + height), slice(1 + dx, 1 + dx + width))
                  for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy]
        count = np.sum([held[at] for at in around], axis=0)
        new = ~known & (count > 0.0)
        grid[new] = np.sum([padded[at][new] for at in around], axis=0) / count[new].reshape(-1, *[1] * (grid.ndim - 2))
        known |= new
    return grid


def grid_faces(rows: int, columns: int) -> npt.NDArray[np.int32]:
    """The quads of a grid of vertices stored row by row, facing up when columns run east and rows
    north."""
    index = np.arange(rows * columns, dtype=np.int32).reshape(rows, columns)
    return np.stack((index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]), axis=-1).reshape(-1, 4)


def grid_mesh(name: str, kept: npt.NDArray[np.bool_], x: Array, y: Array, z: Array,
              attributes: Mapping[str, Array]) -> bpy.types.Mesh:
    """The quads of a grid whose ``kept`` (rows - 1 x columns - 1) is True, with ``attributes`` (rows x
    columns, or x 3) on their vertices, and UVs over the whole grid."""
    rows, columns = z.shape
    faces = grid_faces(rows, columns)[kept.ravel()]
    used, compact = np.unique(faces, return_inverse=True)
    row, column = np.divmod(used, columns)
    positions = np.column_stack((x[column], y[row], z.ravel()[used]))
    uvs = np.column_stack((column / (columns - 1), row / (rows - 1)))
    values = {key: value.reshape(rows * columns, *value.shape[2:])[used] for key, value in attributes.items()}
    return make_mesh(name, positions, compact.reshape(-1, 4), uvs=uvs, attributes=values)


def add_object(name: str, data: bpy.types.ID | None, collection: bpy.types.Collection, *,
               part: str | None = None, materials: Sequence[bpy.types.Material] = ()) -> bpy.types.Object:
    """A new object in ``collection``, its mesh all in one part (``agent.parts``)."""
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    if isinstance(data, bpy.types.Mesh):
        for each in materials:
            data.materials.append(each)
        if part is not None:
            _ = stamp(obj, part)
    return obj


class Nodes:
    """Builds a node tree a node at a time, each placed right of the last."""

    def __init__(self, tree: bpy.types.NodeTree) -> None:
        self.tree: bpy.types.NodeTree = tree
        self._at: int = 0

    def add(self, kind: str, inputs: Mapping[str | int, Any] | None = None, **settings: Any) -> Any:
        """A new node: ``settings`` are its properties, ``inputs`` values or sockets by name or index."""
        node: Any = self.tree.nodes.new(kind)
        node.location = (180.0 * (self._at // 4), -220.0 * (self._at % 4))
        self._at += 1
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            socket = node.inputs[key]
            if isinstance(value, bpy.types.NodeSocket):
                _ = self.tree.links.new(value, socket)
            else:
                socket.default_value = value
        return node

    def math(self, operation: str, *values: Any, clamp: bool = False) -> Any:
        """A Math node's result."""
        return self.add("ShaderNodeMath", dict(enumerate(values)), operation=operation, use_clamp=clamp).outputs[0]

    def vector(self, operation: str, *values: Any, scale: Any = None) -> Any:
        """A Vector Math node's vector."""
        inputs: dict[str | int, Any] = dict(enumerate(values))
        if scale is not None:
            inputs["Scale"] = scale
        return self.add("ShaderNodeVectorMath", inputs, operation=operation).outputs["Vector"]

    def ramp(self, value: Any, low: float, high: float, to_low: float = 0.0, to_high: float = 1.0) -> Any:
        """``value`` from low..high smoothly to to_low..to_high, held outside."""
        return self.add("ShaderNodeMapRange", {"Value": value, "From Min": low, "From Max": high, "To Min": to_low,
                                               "To Max": to_high}, interpolation_type='SMOOTHSTEP').outputs["Result"]

    def mix(self, share: Any, a: Any, b: Any, blend: str = 'MIX') -> Any:
        """Two colours mixed."""
        node = self.add("ShaderNodeMix", data_type='RGBA', blend_type=blend)
        for socket, value in ((node.inputs[0], share), (node.inputs[6], a), (node.inputs[7], b)):
            if isinstance(value, bpy.types.NodeSocket):
                _ = self.tree.links.new(value, socket)
            else:
                socket.default_value = value
        return node.outputs[2]

    def attribute(self, name: str, output: str = "Color") -> Any:
        """A mesh attribute's value: its ``Color``, ``Vector``, ``Fac`` or ``Alpha``."""
        return self.add("ShaderNodeAttribute", attribute_name=name).outputs[output]

    def noise(self, position: Any, scale: float, detail: float = 3.0, output: str = "Fac", **inputs: Any) -> Any:
        """A noise texture's value."""
        return self.add("ShaderNodeTexNoise", {"Vector": position, "Scale": scale, "Detail": detail, **inputs}
                        ).outputs[output]

    def place(self, origin: Sequence[float] = (0.0, 0.0)) -> Any:
        """The place on the object, metres; ``origin``: where its own middle counts as being."""
        there = self.add("ShaderNodeTexCoord").outputs["Object"]
        return self.vector('ADD', there, (float(origin[0]), float(origin[1]), 0.0)) if any(origin) else there

    def seconds(self) -> Any:
        """The scene's time in seconds, by a driver (a simple expression: no script to allow)."""
        node = self.add("ShaderNodeValue")
        curve: Any = node.outputs[0].driver_add("default_value")
        curve.driver.expression = "frame / 24"
        return node.outputs[0]


def material(name: str, color: Sequence[float], roughness: float = 0.9) -> tuple[bpy.types.Material, Nodes, Any]:
    """A new material, its node builder and its Principled BSDF."""
    made = bpy.data.materials.new(name)
    made[TAG] = True
    made.diffuse_color = (*color, 1.0)
    made.roughness = roughness
    tree = made.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)
    shader = nodes.add("ShaderNodeBsdfPrincipled", {"Base Color": (*color, 1.0), "Roughness": roughness})
    shader.location = (2600.0, 0.0)
    output = nodes.add("ShaderNodeOutputMaterial", {"Surface": shader.outputs[0]})
    output.location = (2900.0, 0.0)
    return made, nodes, shader


def parts(home: bpy.types.Collection) -> list[bpy.types.ID]:
    """The objects and collections a landscape's record refers to that are still in the file."""
    return [part for each in home[LANDSCAPE].get(PARTS, ()) if isinstance(part := each.get("part"), bpy.types.ID)]


def keep(home: bpy.types.Collection, *blocks: object) -> None:
    """Count objects, and collections, added to a landscape's collection as its own: ``remove`` takes them with it."""
    record = home[LANDSCAPE]
    new = [block for block in blocks if isinstance(block, bpy.types.Object | bpy.types.Collection)]
    if PARTS not in record and "objects" in record:  # one from before records held references
        record["objects"] = [*record["objects"], *(block.name for block in new)]
        return
    record[PARTS] = [{"part": part} for part in dict.fromkeys((*parts(home), *new))]
