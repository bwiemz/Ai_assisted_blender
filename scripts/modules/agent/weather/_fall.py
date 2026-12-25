# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Rain and snow as they fall. Where each drop is follows from the frame alone: nothing is simulated and
nothing is stored, so any frame can be looked at first, and a farm's machines agree. The drops there are
fill a box in front of the camera and belong to the place, not to the camera: one that moves goes past them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import bpy

from .._stage import OWN
from ..landscape._make import Nodes
from ._dials import SLOT, Dials
from ._roofs import Roofs

__all__ = ("BOLTS", "bolt_group", "drops_look", "fall_group")

#: How far off lightning strikes, in metres, and how many shapes of it there are.
_FAR, BOLTS = 900.0, 5


@dataclass(frozen=True)
class _Falling:
    """What falls: how many at most, in how large a box, how fast, how big, and how long it is drawn out for."""

    setting: str
    count: int
    wide: float
    tall: float
    speed: float
    size: float
    #: The narrowest it is drawn, as a share of how far off it is: thinner than a pixel it would only flicker.
    thin: float
    #: The time in seconds it is seen moving for, as by a camera's shutter.
    seen: float
    sway: float


_RAIN = _Falling("rain", 18000, 26.0, 15.0, 8.0, 0.002, 0.0008, 1.0 / 50.0, 0.0)
_SNOW = _Falling("snowfall", 26000, 22.0, 13.0, 1.25, 0.0085, 0.0015, 1.0 / 90.0, 0.14)


class _Geometry(Nodes):
    """The nodes that only geometry has."""

    def numbered(self, points: Any) -> Any:
        """Points that keep their number, and so what ``chance`` gives them, when others are taken away."""
        return self.add("GeometryNodeSetID", {"Geometry": points, "ID": self.index}).outputs[0]

    def chance(self, seed: Any, *, number: Any = None) -> Any:
        """0 to 1 for each drop, another for each ``seed`` (a whole number)."""
        its = self.add("GeometryNodeInputID").outputs[0] if number is None else number
        inputs: dict[str | int, Any] = {"ID": its, "Seed": seed}
        return self.add("FunctionNodeRandomValue", inputs, data_type='FLOAT').outputs[0]

    @property
    def index(self) -> Any:
        return self.add("GeometryNodeInputIndex").outputs[0]

    def combine(self, x: Any, y: Any, z: Any) -> Any:
        return self.add("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z}).outputs[0]

    def split(self, vector: Any) -> Any:
        return self.add("ShaderNodeSeparateXYZ", {0: vector}).outputs

    def length(self, vector: Any) -> Any:
        return self.add("ShaderNodeVectorMath", {0: vector}, operation='LENGTH').outputs["Value"]

    def whole(self, value: Any) -> Any:
        return self.add("FunctionNodeFloatToInt", {0: value}, rounding_mode='FLOOR').outputs[0]


def _view(g: _Geometry, camera: bpy.types.Object | None, middle: tuple[float, float, float]) -> tuple[Any, Any]:
    """Where the camera is, and the way it looks; without one, the middle of the scene."""
    if camera is None:
        return g.combine(*middle), g.combine(0.0, 0.0, 0.0)
    active = g.add("GeometryNodeInputActiveCamera").outputs[0]
    placed = g.add("GeometryNodeObjectInfo", {"Object": active}, transform_space='RELATIVE').outputs
    ahead = g.add("FunctionNodeRotateVector", {"Vector": (0.0, 0.0, -1.0), "Rotation": placed["Rotation"]}).outputs[0]
    return placed["Location"], ahead


def _top(g: _Geometry, roofs: Roofs, x: Any, y: Any) -> Any:
    """How high the topmost thing is at a place; far down where there is nothing."""
    at = g.combine(g.math('DIVIDE', g.math('SUBTRACT', x, roofs.corner[0]), roofs.side),
                   g.math('DIVIDE', g.math('SUBTRACT', y, roofs.corner[1]), roofs.side), 0.0)
    seen = g.add("GeometryNodeImageTexture", {"Image": roofs.image, "Vector": at}, interpolation='Closest',
                 extension='CLIP').outputs
    height = g.add("FunctionNodeSeparateColor", {0: seen["Color"]}).outputs[0]
    there = g.math('GREATER_THAN', seen["Alpha"], 0.5)
    return g.add("ShaderNodeMix", {0: there, 2: -1e6, 3: g.math('ADD', height, roofs.base)}, data_type='FLOAT').outputs[0]


def _sheet(g: _Geometry, sides: int = 6) -> Any:
    """The outline of a drop: a flat ellipse one wide and one long, upright and facing along Y."""
    round_ = g.add("GeometryNodeMeshCircle", {"Vertices": sides, "Radius": 0.5}, fill_type='NGON').outputs[0]
    return g.add("GeometryNodeTransform", {"Geometry": round_, "Rotation": (math.pi / 2.0, 0.0, 0.0)}).outputs[0]


def _wind(g: _Geometry, dials: Dials) -> Any:
    """Where the wind carries things in a second."""
    return g.combine(dials("-wind * sin(wind_from * 0.0174533)"), dials("-wind * cos(wind_from * 0.0174533)"), 0.0)


def _near(g: _Geometry, places: Any, middle: Any, wide: float) -> tuple[Any, Any]:
    """Places on the ground, moved by whole widths of the box until they are in it."""
    out = []
    for value, centre in zip(places, middle, strict=True):
        start = g.math('SUBTRACT', centre, wide / 2.0)
        out.append(g.math('ADD', start, g.math('FLOORED_MODULO', g.math('SUBTRACT', value, start), wide)))
    return out[0], out[1]


def _falling(g: _Geometry, dials: Dials, what: _Falling, roofs: Roofs, eye: Any, ahead: Any) -> Any:
    """Everything of one kind that is in the air, as one mesh."""
    time = g.add("GeometryNodeInputSceneTime").outputs["Seconds"]
    looks = g.split(ahead)
    level = g.split(g.vector('NORMALIZE', g.combine(looks[0], looks[1], 0.0)))
    from_ = g.split(eye)
    middle = [g.math('MULTIPLY_ADD', level[k], what.wide * 0.38, from_[k]) for k in (0, 1)]
    bottom = g.math('ADD', g.math('MULTIPLY_ADD', looks[2], what.tall * 0.3, from_[2]), -what.tall / 2.0)
    speed = g.math('MULTIPLY', g.math('MULTIPLY_ADD', g.chance(1), 0.4, 0.8), what.speed)
    # It falls without end, and the box is filled again from above: each time round it is another drop.
    down = g.math('SUBTRACT', g.math('MULTIPLY', g.chance(2), what.tall), g.math('MULTIPLY', speed, time))
    turns = g.math('FLOOR', g.math('DIVIDE', g.math('SUBTRACT', down, bottom), what.tall))
    z = g.math('SUBTRACT', down, g.math('MULTIPLY', turns, what.tall))
    round_ = g.whole(turns)
    x = g.math('MULTIPLY', g.chance(round_, number=g.math('ADD', g.index, 100000.0)), what.wide)
    y = g.math('MULTIPLY', g.chance(round_, number=g.math('ADD', g.index, 200000.0)), what.wide)
    # Carried along by the wind for as long as it has been coming down. So a wind that rises tilts the
    # rain, and does not send it off by all the seconds there have been.
    wind = _wind(g, dials)
    blown = g.split(g.vector('SCALE', wind, scale=g.math('DIVIDE', g.math('SUBTRACT', roofs.base, z), speed)))
    x, y = g.math('ADD', x, blown[0]), g.math('ADD', y, blown[1])
    if what.sway:
        beat = g.math('MULTIPLY_ADD', time, g.math('MULTIPLY_ADD', g.chance(3), 1.2, 0.8),
                      g.math('MULTIPLY', g.chance(4), 2.0 * math.pi))
        x = g.math('MULTIPLY_ADD', g.math('SINE', beat), what.sway, x)
        y = g.math('MULTIPLY_ADD', g.math('COSINE', g.math('MULTIPLY', beat, 0.83)), what.sway, y)
    x, y = _near(g, (x, y), middle, what.wide)
    place = g.combine(x, y, z)
    count = g.whole(dials(f"{what.count} * {what.setting}"))
    points = g.numbered(g.add("GeometryNodePoints", {"Count": count, "Position": place, "Radius": 0.01}).outputs[0])
    here = g.add("GeometryNodeInputPosition").outputs[0]
    # Looked at from the point it is at, as speed and wind there were its own.
    speed = g.math('MULTIPLY', g.math('MULTIPLY_ADD', g.chance(1), 0.4, 0.8), what.speed)
    way = g.vector('ADD', wind, g.combine(0.0, 0.0, g.math('MULTIPLY', speed, -1.0)))
    course = g.vector('NORMALIZE', way)
    covered: Any = None
    ahead_ = g.math('MULTIPLY_ADD', g.length(way), -0.5 * what.seen, -what.size)  # its lower end is the first to touch
    for back in (ahead_, 0.0, 1.2, 3.5, 9.0):  # and up the way it came: has it been through a roof?
        up = g.split(g.vector('SUBTRACT', here, g.vector('SCALE', course, scale=back)))
        under = g.math('LESS_THAN', up[2], _top(g, roofs, up[0], up[1]))
        covered = under if covered is None else g.math('MAXIMUM', covered, under)
    to_eye = g.vector('SUBTRACT', eye, here)
    far = g.length(to_eye)
    gone = g.math('MAXIMUM', covered, g.math('LESS_THAN', far, 0.45))
    points = g.add("GeometryNodeDeleteGeometry", {"Geometry": points, "Selection": g.math('GREATER_THAN', gone, 0.5)},
                   domain='POINT').outputs[0]
    broad = g.math('MULTIPLY_ADD', g.chance(5), 0.7 * what.size, 0.65 * what.size)
    across = g.math('MAXIMUM', broad, g.math('MULTIPLY', far, what.thin))
    along = g.math('MULTIPLY_ADD', g.length(way), what.seen, across)
    turned = g.add("FunctionNodeAxesToRotation", {"Primary Axis": course, "Secondary Axis": to_eye}, primary_axis='Z',
                   secondary_axis='Y').outputs[0]
    placed = g.add("GeometryNodeInstanceOnPoints", {
        "Points": points, "Instance": _sheet(g, 4 if what is _RAIN else 7), "Rotation": turned,
        "Scale": g.combine(across, across, along)}).outputs[0]
    return g.add("GeometryNodeRealizeInstances", {"Geometry": placed}).outputs[0]


def _splashes(g: _Geometry, dials: Dials, roofs: Roofs, eye: Any, ahead: Any) -> Any:
    """Drops that burst where they land, near the camera, on whatever is topmost there."""
    wide, count, every, lasts = 15.0, 3800, 0.5, 0.17
    time = g.add("GeometryNodeInputSceneTime").outputs["Seconds"]
    looks, from_ = g.split(ahead), g.split(eye)
    level = g.split(g.vector('NORMALIZE', g.combine(looks[0], looks[1], 0.0)))
    middle = [g.math('MULTIPLY_ADD', level[k], wide * 0.42, from_[k]) for k in (0, 1)]
    beat = g.math('ADD', g.math('DIVIDE', time, every), g.chance(11))
    number = g.whole(beat)
    x = g.math('MULTIPLY', g.chance(number, number=g.math('ADD', g.index, 300000.0)), wide)
    y = g.math('MULTIPLY', g.chance(number, number=g.math('ADD', g.index, 400000.0)), wide)
    x, y = _near(g, (x, y), middle, wide)
    top = _top(g, roofs, x, y)
    points = g.numbered(g.add("GeometryNodePoints", {
        "Count": g.whole(dials(f"{count} * rain")), "Position": g.combine(x, y, top), "Radius": 0.01}).outputs[0])
    here = g.add("GeometryNodeInputPosition").outputs[0]
    at = g.split(here)
    age = g.math('MULTIPLY', g.math('FRACT', g.math('ADD', g.math('DIVIDE', time, every), g.chance(11))), every / lasts)
    # None beside an edge: the picture of the roofs is not fine enough to say which side it is on.
    step = 1.5 * roofs.cell
    edge: Any = None
    for dx, dy in ((step, 0.0), (0.0, step), (-step, -step)):
        beside = _top(g, roofs, g.math('ADD', at[0], dx), g.math('ADD', at[1], dy))
        rise = g.math('ABSOLUTE', g.math('SUBTRACT', beside, at[2]))
        edge = rise if edge is None else g.math('MAXIMUM', edge, rise)
    far = g.length(g.vector('SUBTRACT', eye, here))
    gone = g.math('MAXIMUM', g.math('GREATER_THAN', age, 1.0), g.math('GREATER_THAN', edge, max(0.25, 1.2 * step)))
    gone = g.math('MAXIMUM', gone, g.math('LESS_THAN', far, 0.6))
    gone = g.math('MAXIMUM', gone, g.math('LESS_THAN', at[2], roofs.base - 1.0))  # nothing there for it to land on
    points = g.add("GeometryNodeDeleteGeometry", {"Geometry": points, "Selection": g.math('GREATER_THAN', gone, 0.5)},
                   domain='POINT').outputs[0]
    # A crown: a cone's side with gaps in it, open at the top.
    cone = g.add("GeometryNodeMeshCone", {"Vertices": 9, "Side Segments": 1, "Radius Top": 1.0, "Radius Bottom": 0.45,
                                          "Depth": 1.0}, fill_type='NONE').outputs[0]
    odd = g.math('GREATER_THAN', g.math('MODULO', g.index, 3.0), 0.5)
    crown = g.add("GeometryNodeDeleteGeometry", {"Geometry": cone, "Selection": odd}, domain='FACE').outputs[0]
    size = g.math('MAXIMUM', g.math('MULTIPLY_ADD', g.chance(12), 0.007, 0.006), g.math('MULTIPLY', far, 0.0011))
    spread = g.math('MULTIPLY', size, g.math('MULTIPLY_ADD', age, 0.9, 0.35))
    high = g.math('MULTIPLY', g.math('MULTIPLY', size, 5.0), g.math('MULTIPLY', age, g.math('SUBTRACT', 1.0, age)))
    placed = g.add("GeometryNodeInstanceOnPoints", {"Points": points, "Instance": crown,
                                                   "Scale": g.combine(spread, spread, high)}).outputs[0]
    return g.add("GeometryNodeRealizeInstances", {"Geometry": placed}).outputs[0]


def fall_group(control: bpy.types.Object, roofs: Roofs, looks: tuple[bpy.types.Material, bpy.types.Material],
               middle: tuple[float, float, float], camera: bpy.types.Object | None) -> bpy.types.GeometryNodeTree:
    """
    The modifier's node group that makes the rain, its splashes and the snow.

    :param looks: What rain is made of, and snow.
    :param middle: Where it falls when there is no camera to fall in front of.
    """
    tree: Any = bpy.data.node_groups.new("Weather Falling", 'GeometryNodeTree')
    tree[OWN], tree.is_modifier = "WEATHER", True
    tree.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    g = _Geometry(tree)
    dials = Dials(g, control)
    eye, ahead = _view(g, camera, middle)
    parts = []
    for made, look in (((_falling(g, dials, _RAIN, roofs, eye, ahead), _splashes(g, dials, roofs, eye, ahead)), looks[0]),
                       ((_falling(g, dials, _SNOW, roofs, eye, ahead),), looks[1])):
        for each in made:
            parts.append(g.add("GeometryNodeSetMaterial", {"Geometry": each, "Material": look}).outputs[0])
    join = g.add("GeometryNodeJoinGeometry")
    for part in parts:
        _ = tree.links.new(part, join.inputs[0])
    _ = g.add("NodeGroupOutput", {0: join.outputs[0]})
    return tree


def drops_look(name: str, share: float) -> bpy.types.Material:
    """What a drop or a flake is made of: ``share`` of the light is stopped by it, from before or from behind."""
    look = bpy.data.materials.new(name)
    look[OWN] = "WEATHER"
    look.diffuse_color = (0.8, 0.85, 0.92, 1.0)
    tree = look.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)
    front = nodes.add("ShaderNodeBsdfDiffuse", {"Color": (0.92, 0.95, 1.0, 1.0)}).outputs[0]
    back = nodes.add("ShaderNodeBsdfTranslucent", {"Color": (0.92, 0.95, 1.0, 1.0)}).outputs[0]
    both = nodes.add("ShaderNodeMixShader", {0: 0.5, 1: front, 2: back}).outputs[0]
    clear = nodes.add("ShaderNodeBsdfTransparent").outputs[0]
    _ = nodes.add("ShaderNodeOutputMaterial", {"Surface": nodes.add("ShaderNodeMixShader", {0: share, 1: clear, 2: both}
                                                                   ).outputs[0]})
    return look


# -- Lightning ------------------------------------------------------------------------------------


def bolt_group(control: bpy.types.Object, shapes: bpy.types.Collection, look: bpy.types.Material,
               middle: tuple[float, float, float], camera: bpy.types.Object | None, base: float
               ) -> bpy.types.GeometryNodeTree:
    """The modifier's node group that stands one of the ``shapes`` far off for each stroke of lightning."""
    tree: Any = bpy.data.node_groups.new("Weather Lightning", 'GeometryNodeTree')
    tree[OWN], tree.is_modifier = "WEATHER", True
    tree.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    g = _Geometry(tree)
    dials = Dials(g, control)
    eye, _ahead = _view(g, camera, middle)
    number = g.whole(g.math('DIVIDE', g.add("GeometryNodeInputSceneTime").outputs["Seconds"], SLOT))
    bearing = g.math('MULTIPLY_ADD', g.math('SUBTRACT', g.chance(number, number=7), 0.5), 0.95,
                     float(math.radians(control["storm_bearing"])))
    reach = _FAR
    if camera is not None and isinstance(camera.data, bpy.types.Camera):
        reach = min(_FAR, 0.8 * float(camera.data.clip_end))  # or it would be cut off with all that is past it
    seen = g.split(eye)
    place = g.combine(g.math('MULTIPLY_ADD', g.math('SINE', bearing), reach, seen[0]),
                      g.math('MULTIPLY_ADD', g.math('COSINE', bearing), reach, seen[1]), base)
    point = g.add("GeometryNodePoints", {"Count": g.whole(dials("1.0 if flash > 0.02 else 0.0")), "Position": place}
                  ).outputs[0]
    kinds = g.add("GeometryNodeCollectionInfo", {"Collection": shapes, "Separate Children": True, "Reset Children": True}
                  ).outputs[0]
    which = g.whole(g.math('MULTIPLY', g.chance(number, number=9), BOLTS - 0.001))
    placed = g.add("GeometryNodeInstanceOnPoints", {
        "Points": point, "Instance": kinds, "Pick Instance": True, "Instance Index": which,
        "Rotation": g.combine(0.0, 0.0, g.math('MULTIPLY', bearing, -1.0)),
        "Scale": (reach, reach, reach)}).outputs[0]
    made = g.add("GeometryNodeSetMaterial", {"Geometry": g.add("GeometryNodeRealizeInstances", {"Geometry": placed}
                                                               ).outputs[0], "Material": look}).outputs[0]
    _ = g.add("NodeGroupOutput", {0: made})
    return tree
