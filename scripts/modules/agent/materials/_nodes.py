# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false

"""
The node groups materials are put together from: where on the object a point is (``PLACE``), its worn edges and
its hollows, and the weather. ``Group`` builds one; ``group`` gives the file's own of a name, made once.

Height is in metres and never reads the edges or the hollows: those are traced with a few rays for each point,
and a bump made of them would be noise.
"""

from __future__ import annotations

__all__ = ("CHANNELS", "HOLLOWS", "LAYERS", "Group", "Input", "group", "helper")

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import bpy

from .._materials import EDGES, PLACE
from ..landscape._make import Nodes

#: Marks a node group of these with the version of its making.
_MARK = "agent_material_group"
_VERSION = 1

HOLLOWS = "Hollows"
#: What goes from a kind through each layer of weather to the shader.
CHANNELS = ("Color", "Roughness", "Metallic", "Height", "Low", "Cover", "Coat")

_SOCKETS = {bool: 'NodeSocketBool', float: 'NodeSocketFloat', int: 'NodeSocketFloat', tuple: 'NodeSocketColor'}


@dataclass(frozen=True)
class Input:
    """
    A socket of a group.

    :ivar kind: ``VECTOR`` or ``COLOR`` for three numbers; anything else goes by the default.
    :ivar subtype: ``FACTOR`` or ``DISTANCE``.
    """

    name: str
    default: Any = 0.0
    low: float | None = None
    high: float | None = None
    note: str = ""
    kind: str = ""
    subtype: str = 'NONE'


class Group(Nodes):
    """A node group being made: its inputs by name, and what materials are made of."""

    def __init__(self, tree: bpy.types.NodeTree) -> None:
        super().__init__(tree)
        self._in: Any = self.add("NodeGroupInput")

    def get(self, name: str) -> Any:
        """An input's value."""
        return self._in.outputs[name]

    # -- Numbers

    def add_up(self, *values: Any) -> Any:
        total = values[0]
        for value in values[1:]:
            total = self.math('ADD', total, value)
        return total

    def times(self, *values: Any) -> Any:
        total = values[0]
        for value in values[1:]:
            total = self.math('MULTIPLY', total, value)
        return total

    def less(self, a: Any, b: Any) -> Any:
        return self.math('SUBTRACT', a, b)

    def rest(self, value: Any) -> Any:
        """One minus it."""
        return self.math('SUBTRACT', 1.0, value)

    def blend(self, share: Any, a: Any, b: Any) -> Any:
        """Two numbers mixed."""
        node = self.add("ShaderNodeMix", {0: share, 2: a, 3: b}, data_type='FLOAT')
        return node.outputs[0]

    def cover(self, value: Any, amount: Any, soft: float = 0.1) -> Any:
        """
        Where a value of 0 to 1 is among the highest ``amount``: none of it at 0, all at 1.

        The last factor is 0 or 1: with none of it, Cycles sees that all of this comes to nothing and leaves it out.
        """
        low = self.less(1.0, self.times(amount, 1.0 + soft))
        node = self.add("ShaderNodeMapRange", {"Value": value, "From Min": low, "From Max": self.add_up(low, soft)},
                        interpolation_type='SMOOTHSTEP')
        return self.times(node.outputs["Result"], self.math('CEIL', amount))

    # -- Vectors and colours

    def xyz(self, x: Any = 0.0, y: Any = 0.0, z: Any = 0.0) -> Any:
        return self.add("ShaderNodeCombineXYZ", {"X": x, "Y": y, "Z": z}).outputs[0]

    def split(self, vector: Any) -> tuple[Any, Any, Any]:
        node = self.add("ShaderNodeSeparateXYZ", {0: vector})
        return node.outputs[0], node.outputs[1], node.outputs[2]

    def scaled(self, vector: Any, x: float, y: float, z: float) -> Any:
        return self.vector('MULTIPLY', vector, (x, y, z))

    def length(self, vector: Any) -> Any:
        return self.add("ShaderNodeVectorMath", {0: vector}, operation='LENGTH').outputs["Value"]

    def dot(self, a: Any, b: Any) -> Any:
        return self.add("ShaderNodeVectorMath", {0: a, 1: b}, operation='DOT_PRODUCT').outputs["Value"]

    def shade(self, colour: Any, by: Any) -> Any:
        """A colour made lighter or darker."""
        return self.vector('SCALE', colour, scale=by)

    def colour(self, share: Any, a: Any, b: Any) -> Any:
        """Two colours mixed; a tuple of three will do."""
        first, second = ((*c, 1.0) if isinstance(c, tuple) else c for c in (a, b))
        return self.mix(share, first, second)

    def choose(self, share: Any, a: Any, b: Any) -> Any:
        """Two vectors mixed."""
        node = self.add("ShaderNodeMix", {0: share, 4: a, 5: b}, data_type='VECTOR')
        return node.outputs[1]

    # -- Patterns

    def clouds(self, point: Any, scale: float, detail: float = 4.0, rough: float = 0.55) -> Any:
        """Noise spread over 0 to 1."""
        return self.ramp(self.noise(point, scale, detail, Roughness=rough), 0.28, 0.72)

    def bent(self, point: Any, scale: float, by: float, detail: float = 1.0) -> Any:
        """A place moved about by noise, by so many metres."""
        off = self.vector('SUBTRACT', self.noise(point, scale, detail, "Color"), (0.5, 0.5, 0.5))
        return self.vector('ADD', point, self.vector('SCALE', off, scale=2.0 * by))

    def random(self, at: Any) -> tuple[Any, Any, Any]:
        """Three random numbers for a cell."""
        return self.split(self.add("ShaderNodeTexWhiteNoise", {"Vector": at}, noise_dimensions='3D').outputs["Color"])

    def cells(self, point: Any, scale: Any, feature: str = 'F1', output: str = "Distance", *, flat: bool = False,
              randomness: float = 1.0) -> Any:
        """A Voronoi texture's value."""
        return self.add("ShaderNodeTexVoronoi", {"Vector": point, "Scale": scale, "Randomness": randomness},
                        feature=feature, voronoi_dimensions='2D' if flat else '3D').outputs[output]

    def cracks(self, point: Any, scale: float, amount: Any, width: float = 0.03) -> Any:
        """Thin cracks, in more places the more there are: 1 in one, 0 beside it."""
        near = self.cells(self.bent(point, 2.4 * scale, 0.15 / scale, 3.0), scale, 'DISTANCE_TO_EDGE')
        line = self.ramp(near, 0.0, width, 1.0, 0.0)
        return self.times(line, self.cover(self.clouds(point, 0.9 * scale, 2.0), amount, 0.3))

    def scratches(self, point: Any, amount: Any) -> Any:
        """Fine straight scratches, a few ways across."""
        lines = [self.noise(self.vector('MULTIPLY', self.vector('ADD', point, self.vector('SCALE', self.vector(
                     'CROSS_PRODUCT', point, way), scale=0.7)), stretch), 1.0, 1.0)
                 for way, stretch in (((0.3, 0.8, 0.5), (3.0, 420.0, 5.0)), ((0.7, -0.2, 0.6), (380.0, 4.0, 3.0)),
                                      ((-0.5, 0.4, 0.7), (4.0, 3.0, 460.0)))]
        most = self.math('MAXIMUM', self.math('MAXIMUM', lines[0], lines[1]), lines[2])
        least = self.blend(amount, 0.92, 0.66)
        node = self.add("ShaderNodeMapRange", {"Value": most, "From Min": least, "From Max": self.add_up(least, 0.05)})
        return self.times(node.outputs["Result"], self.ramp(self.noise(point, 5.0, 2.0), 0.35, 0.6))

    def laid(self, flat: Any, width: Any, height: Any, offset: Any = 0.0) -> tuple[Any, Any, Any]:
        """
        Rows of pieces: which piece a place is in (a vector), how far it is from the piece's edge, in
        metres, and which row. ``offset`` moves each row by a share of a piece: 0.5 each other row, or by chance if 2.
        """
        u, v, _ = self.split(flat)
        across = self.math('DIVIDE', v, height)
        row = self.math('FLOOR', across)
        if offset == 2:
            shift = self.random(self.xyz(row, 7.0, 3.0))[0]
        else:
            shift = self.times(self.math('FLOORED_MODULO', row, 2.0), offset)
        along = self.add_up(self.math('DIVIDE', u, width), shift)
        column = self.math('FLOOR', along)
        near = [self.times(self.math('PINGPONG', value, 0.5), size) for value,
                size in ((along, width), (across, height))]
        # PINGPONG with 0.5 is the distance to the nearest whole number.
        return self.xyz(column, row, 0.0), self.math('MINIMUM', *near), row

    def finish(self, outputs: Mapping[str, Any]) -> None:
        """Give the group its outputs."""
        assert self.tree.interface is not None
        for name in outputs:
            vector = name in ("Point", "Flat")
            _ = self.tree.interface.new_socket(name, in_out='OUTPUT', socket_type=(
                'NodeSocketColor' if "Color" in name else 'NodeSocketVector' if vector else 'NodeSocketFloat'))
        _ = self.add("NodeGroupOutput", outputs)


def group(name: str, inputs: Sequence[Input], build: Callable[[Group], Mapping[str, Any]]) -> bpy.types.NodeTree:
    """The file's node group of a name and this version: found, or made."""
    for tree in bpy.data.node_groups:
        if tree.library is None and tree.get(_MARK) == f"{name}/{_VERSION}":
            return tree
    tree = bpy.data.node_groups.new(f"Agent {name}", 'ShaderNodeTree')
    tree[_MARK] = f"{name}/{_VERSION}"
    for item in inputs:
        kind = {"VECTOR": 'NodeSocketVector', "COLOR": 'NodeSocketColor'}.get(item.kind) or _SOCKETS[type(item.default)]
        socket: Any = tree.interface.new_socket(item.name, in_out='INPUT', socket_type=kind, description=item.note)
        if kind == 'NodeSocketFloat':
            socket.subtype = item.subtype
            socket.min_value = -1e6 if item.low is None else item.low
            socket.max_value = 1e6 if item.high is None else item.high
        socket.default_value = (*item.default, 1.0) if kind == 'NodeSocketColor' else item.default
    made = Group(tree)
    made.finish(build(made))
    return tree


# -- Where a point is ------------------------------------------------------------------------------


def _place(g: Group) -> dict[str, Any]:
    """
    In metres along the object's own axes, whatever its scale. ``Flat`` lies on whichever side of a box the face is
    most turned to, upright on its walls.
    """
    where = g.add("ShaderNodeTexCoord")
    scale = [g.length(g.add("ShaderNodeVectorTransform", {0: axis}, vector_type='VECTOR', convert_from='OBJECT',
                            convert_to='WORLD').outputs[0]) for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                                                                         (0.0, 0.0, 1.0))]
    metres = g.vector('MULTIPLY', where.outputs["Object"], g.xyz(*scale))
    shrink = g.math('DIVIDE', 1.0, g.get("Size"))
    face = g.add("ShaderNodeNewGeometry")
    turned = g.add("ShaderNodeVectorTransform", {0: face.outputs["True Normal"]}, vector_type='NORMAL',
                   convert_from='WORLD', convert_to='OBJECT').outputs[0]
    nx, ny, nz = g.split(g.vector('ABSOLUTE', turned))
    x, y, z = g.split(metres)
    wall = g.choose(g.math('GREATER_THAN', nx, ny), g.xyz(x, z), g.xyz(y, z))
    flat = g.choose(g.math('GREATER_THAN', nz, g.math('MAXIMUM', nx, ny)), wall, g.xyz(x, y))
    flat = g.vector('SCALE', g.choose(g.get("By UV"), flat, where.outputs["UV"]), scale=shrink)
    own = g.times(g.add("ShaderNodeObjectInfo").outputs["Random"], g.get("Each Its Own"), 91.0)
    seed = g.get("Seed")
    moved = g.xyz(g.add_up(g.times(seed, 7.31), own), g.times(seed, 3.17), g.add_up(g.times(seed, 1.93), own))
    return {"Point": g.vector('ADD', g.vector('SCALE', metres, scale=shrink), moved),
            "Flat": g.vector('ADD', flat, g.xyz(g.times(seed, 7.31), g.times(seed, 3.17))),
            "Up": g.split(face.outputs["Normal"])[2], "Size": g.get("Size")}


def _edges(g: Group) -> dict[str, Any]:
    """1 at an edge that stands out, 0 away from it: how much of the object is close behind the surface."""
    behind = g.add("ShaderNodeAmbientOcclusion", {"Distance": g.get("Width")}, inside=True, only_local=True, samples=6)
    return {"Edges": g.math('MULTIPLY', g.rest(behind.outputs["AO"]), 2.8, clamp=True)}


def _hollows(g: Group) -> dict[str, Any]:
    """1 deep in a corner or where another thing touches, 0 in the open."""
    before = g.add("ShaderNodeAmbientOcclusion", {"Distance": g.times(g.get("Size"), 0.25)}, samples=6)
    return {"Hollows": g.math('MULTIPLY', g.rest(before.outputs["AO"]), 1.6, clamp=True)}


# -- Weather ---------------------------------------------------------------------------------------


def _over(g: Group, mask: Any, **others: Any) -> dict[str, Any]:
    """Something that lies over what is there, where the mask is 1."""
    after = {name: g.get(name) for name in CHANNELS}
    after["Metallic"] = g.times(after["Metallic"], g.rest(mask))
    after["Coat"] = g.times(after["Coat"], g.rest(mask))
    after["Cover"] = g.math('MAXIMUM', after["Cover"], mask)
    return {**after, **others}


def _dirt(g: Group) -> dict[str, Any]:
    point = g.get("Point")
    fine = g.clouds(point, 14.0, 5.0)
    value = g.add_up(g.times(g.clouds(point, 2.3, 5.0), 0.3), g.times(fine, 0.1), g.times(g.get("Low"), 0.25),
                     g.times(g.get("Hollows"), 0.35))
    mask = g.times(g.cover(value, g.get("Amount"), 0.35), g.blend(fine, 0.7, 0.95))
    return _over(g, mask, Color=g.colour(mask, g.get("Color"), g.colour(fine, (0.035, 0.024, 0.015),
                                                                        (0.1, 0.072, 0.045))),
                 Roughness=g.blend(mask, g.get("Roughness"), 0.92))


def _dust(g: Group) -> dict[str, Any]:
    point = g.get("Point")
    lies = g.ramp(g.get("Up"), 0.0, 0.8)
    patchy = g.blend(g.clouds(point, 3.0, 6.0, 0.65), 0.55, 1.0)
    mask = g.times(lies, patchy, g.math('POWER', g.get("Amount"), 0.7), 0.92)
    return _over(g, mask, Color=g.colour(mask, g.get("Color"), (0.36, 0.32, 0.26)),
                 Roughness=g.blend(mask, g.get("Roughness"), 0.95))


def _moss(g: Group) -> dict[str, Any]:
    point = g.get("Point")
    fine = g.clouds(point, 60.0, 2.0, 0.7)
    value = g.add_up(g.times(g.ramp(g.get("Up"), -0.4, 0.95), 0.36), g.times(g.get("Low"), 0.2),
                     g.times(g.clouds(point, 2.0, 5.0, 0.62), 0.44))
    amount = g.get("Amount")
    thick = g.cover(value, amount, 0.12)
    mask = g.cover(g.add_up(value, g.times(g.get("Hollows"), 0.18)), amount, 0.07)
    green = g.colour(g.clouds(point, 5.0, 3.0), (0.032, 0.062, 0.01), (0.115, 0.14, 0.018))
    height = g.times(thick, g.add_up(0.006, g.times(fine, 0.007), g.times(g.clouds(point, 11.0, 1.0), 0.01)))
    return _over(g, mask, Color=g.colour(mask, g.get("Color"), g.shade(green, g.blend(fine, 0.35, 1.25))),
                 Roughness=g.blend(mask, g.get("Roughness"), 0.95),
                 Height=g.add_up(g.times(g.get("Height"), g.rest(g.times(thick, 0.7))), height),
                 Low=g.times(g.get("Low"), g.rest(mask)))


def _wet(g: Group) -> dict[str, Any]:
    point, amount, rough = g.get("Point"), g.get("Amount"), g.get("Roughness")
    patchy = g.cover(g.clouds(point, 1.7, 4.0), g.math('MULTIPLY', amount, 1.4, clamp=True), 0.5)
    # Puddles from a half on: low places of level ground first.
    lies = g.add_up(g.times(g.get("Low"), 0.45), g.times(g.clouds(point, 1.1, 3.0), 0.55))
    pool = g.times(g.cover(lies, g.math('MULTIPLY_ADD', amount, 1.3, -0.65, clamp=True), 0.12),
                   g.ramp(g.get("Up"), 0.95, 0.995))
    soaked = g.times(patchy, g.rest(g.get("Metallic")), rough)  # what is rough and no metal drinks it
    after = {name: g.get(name) for name in CHANNELS}
    colour = g.shade(after["Color"], g.blend(soaked, 1.0, 0.3))
    return {**after, "Color": g.shade(colour, g.blend(pool, 1.0, 0.6)),
            "Roughness": g.blend(pool, g.blend(patchy, rough, g.times(rough, 0.5)), 0.04),
            "Height": g.times(after["Height"], g.rest(pool)),
            "Coat": g.math('MAXIMUM', after["Coat"], g.math('MAXIMUM', g.times(patchy, 0.85), pool))}


def _snow(g: Group) -> dict[str, Any]:
    point, up = g.get("Point"), g.get("Up")
    fine = g.clouds(point, 9.0, 3.0)
    value = g.add_up(g.times(g.ramp(up, 0.1, 0.9), 0.6), g.times(g.clouds(point, 2.6, 5.0), 0.4))
    # None on what faces down, but for the last of it: at 1 all is snow.
    amount = g.get("Amount")
    mask = g.times(g.cover(value, amount, 0.1), g.blend(g.math('POWER', amount, 12.0), g.ramp(up, -0.15, 0.25), 1.0))
    height = g.times(mask, g.add_up(0.02, g.times(fine, 0.008), g.times(g.clouds(point, 170.0, 1.0), 0.0004)))
    return _over(g, mask, Color=g.colour(mask, g.get("Color"), (0.82, 0.86, 0.92)),
                 Roughness=g.blend(mask, g.get("Roughness"), 0.55),
                 Height=g.add_up(g.times(g.get("Height"), g.rest(mask)), height),
                 Low=g.times(g.get("Low"), g.rest(mask)))


_CHANNEL_INPUTS = tuple(Input(name, (0.5, 0.5, 0.5) if name == "Color" else 0.0) for name in CHANNELS)


def _layer(build: Callable[[Group], Mapping[str, Any]], note: str) -> tuple[tuple[Input, ...], Any]:
    return (Input("Amount", 0.0, 0.0, 1.0, note, subtype='FACTOR'), *_CHANNEL_INPUTS,
            Input("Point", (0.0, 0.0, 0.0), kind="VECTOR"), Input("Up"), Input("Hollows")), build


#: Each layer of weather by its setting, in the order they lie: its group's inputs and how it is built.
LAYERS = {"dirt": _layer(_dirt, "How dirty"), "dust": _layer(_dust, "How dusty"),
          "moss": _layer(_moss, "How overgrown"),
          "wet": _layer(_wet, "How wet"), "snow": _layer(_snow, "How snowed on")}

#: The groups that tell where a point is: inputs, and how each is built.
HELPERS = {
    PLACE: ((Input("Size", 1.0, 0.001, 1000.0, "How large the pattern is: 1 is life size"),
             Input("Seed", 0.0, 0.0, 100_000.0, "Another one of the same kind"),
             Input("By UV", 0.0, 0.0, 1.0, "1: flat patterns go by the UV map"),
             Input("Each Its Own", 0.0, 0.0, 1.0, "1: no two objects have the same")), _place),
    EDGES: ((Input("Width", 0.02, 0.0, 1000.0, "How far from an edge it is worn", subtype='DISTANCE'),), _edges),
    HOLLOWS: ((Input("Size", 1.0, 0.001, 1000.0),), _hollows),
}


def helper(name: str) -> bpy.types.NodeTree:
    """The node group ``PLACE``, ``EDGES``, ``HOLLOWS`` or a layer of weather."""
    inputs, build = HELPERS[name] if name in HELPERS else LAYERS[name]
    return group(name.title(), inputs, build)
