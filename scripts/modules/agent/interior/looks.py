# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The materials rooms and furniture are made in (``LOOKS``), and the styles that choose among them
(``STYLES``).

A look is made by nodes, once in a file, and shared by everything in it: change ``Oak`` and every oak
board changes. They read the UVs, which are in metres, so they need no pictures and stay sharp.
"""

from __future__ import annotations

__all__ = ("LOOKS", "STYLES", "Style", "look", "palette")

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import bpy

from ..landscape._make import TAG, Nodes, material
from ..schema import suggest

Colour = tuple[float, float, float]
Recipe = Callable[[Nodes, Any], None]

#: The custom property that says which look a material is.
_MARK = "agent_look"


def _rgba(colour: Colour, by: float = 1.0) -> tuple[float, float, float, float]:
    return (min(colour[0] * by, 1.0), min(colour[1] * by, 1.0), min(colour[2] * by, 1.0), 1.0)


def _uv(nodes: Nodes) -> Any:
    return nodes.add("ShaderNodeTexCoord").outputs["UV"]


def _scaled(nodes: Nodes, place: Any, x: float, y: float) -> Any:
    return nodes.vector('MULTIPLY', place, (x, y, 1.0))


def _give(nodes: Nodes, shader: Any, **sockets: Any) -> None:
    """Set or link the shader's inputs, by name with _ for a space."""
    for name, value in sockets.items():
        socket = shader.inputs[name.replace("_", " ")]
        if isinstance(value, bpy.types.NodeSocket):
            _ = nodes.tree.links.new(value, socket)
        else:
            socket.default_value = value


def _bump(nodes: Nodes, shader: Any, height: Any, distance: float, strength: float = 0.6) -> None:
    node = nodes.add("ShaderNodeBump", {"Height": height, "Strength": strength, "Distance": distance})
    _give(nodes, shader, Normal=node.outputs[0])


def _grain(nodes: Nodes, place: Any, light: Colour, dark: Colour) -> tuple[Any, Any]:
    """Wood along U: its colour, and how deep its pores are."""
    bend = nodes.noise(_scaled(nodes, place, 0.9, 4.0), 1.0, 2.0)
    wide = nodes.noise(nodes.vector('ADD', _scaled(nodes, place, 1.1, 26.0),
                                    nodes.add("ShaderNodeCombineXYZ",
                                              {"Y": nodes.math('MULTIPLY', bend, 6.0)}).outputs[0]),
                       1.0, 3.0, Roughness=0.55)
    pores = nodes.noise(_scaled(nodes, place, 9.0, 260.0), 1.0, 2.0)
    share = nodes.math('ADD', nodes.ramp(wide, 0.3, 0.72, 0.0, 0.8),
                       nodes.math('MULTIPLY', nodes.ramp(pores, 0.5, 0.75), 0.25))
    return nodes.mix(share, _rgba(light), _rgba(dark)), pores


def _wood(light: Colour, dark: Colour, rough: float = 0.42, old: float = 0.0) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        colour, pores = _grain(nodes, place, light, dark)
        height = pores
        if old:
            wear = nodes.noise(_scaled(nodes, place, 2.0, 7.0), 1.0, 5.0, Roughness=0.7)
            colour = nodes.mix(nodes.ramp(wear, 0.45, 0.75, 0.0, old), colour, _rgba(dark, 0.35))
            height = nodes.math('ADD', pores, nodes.math('MULTIPLY', wear, 2.0 * old))
        _give(nodes, shader, Base_Color=colour, Roughness=nodes.ramp(pores, 0.3, 0.8, rough - 0.06, rough + 0.12))
        _bump(nodes, shader, height, 0.0006 + 0.002 * old)
    return make


def _paint(colour: Colour, rough: float = 0.55, *, plaster: float = 0.0) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        fine = nodes.noise(place, 38.0, 3.0)
        if plaster:
            broad = nodes.noise(place, 1.7, 5.0, Roughness=0.6)
            _give(nodes, shader, Base_Color=nodes.mix(nodes.ramp(broad, 0.3, 0.75, 0.0, plaster), _rgba(colour),
                                                      _rgba(colour, 0.72)))
            _bump(nodes, shader, nodes.math('ADD', nodes.math('MULTIPLY', broad, 4.0), fine), 0.006 * plaster + 0.0008)
        else:
            _bump(nodes, shader, fine, 0.0004, 0.35)
        _give(nodes, shader, Roughness=rough)
    return make


def _cloth(colour: Colour, weave: float = 420.0, sheen: float = 0.35, *, second: Colour | None = None) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        threads = [nodes.add("ShaderNodeTexWave", {"Vector": place, "Scale": weave / 6.3, "Distortion": 0.6,
                                                   "Detail": 1.0},
                             bands_direction=way).outputs["Fac"] for way in ('X', 'Y')]
        cross = nodes.math('MULTIPLY', *threads)
        worn = nodes.noise(place, 7.0, 4.0)
        tone = nodes.mix(nodes.ramp(worn, 0.25, 0.8), _rgba(colour, 0.82), _rgba(colour, 1.12))
        if second is not None:
            tone = nodes.mix(nodes.ramp(nodes.add("ShaderNodeTexWave", {"Vector": place, "Scale": 5.0}).outputs["Fac"],
                                        0.55, 0.6),
                             tone, _rgba(second))
        _give(nodes, shader, Base_Color=nodes.mix(nodes.math('MULTIPLY', cross, 0.35), tone, _rgba(colour, 0.55)),
              Roughness=0.92, Sheen_Weight=sheen, Sheen_Roughness=0.4)
        _bump(nodes, shader, cross, 0.0006, 0.5)
    return make


def _velvet(colour: Colour) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        brushed = nodes.noise(_uv(nodes), 9.0, 4.0)
        _give(nodes, shader, Base_Color=nodes.mix(nodes.ramp(brushed, 0.3, 0.75), _rgba(colour, 0.7),
                                                  _rgba(colour, 1.2)),
              Roughness=0.8, Sheen_Weight=0.8, Sheen_Roughness=0.3, Sheen_Tint=_rgba(colour, 2.2))
    return make


def _leather(colour: Colour) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        cells = nodes.add("ShaderNodeTexVoronoi", {"Vector": place, "Scale": 190.0}).outputs["Distance"]
        worn = nodes.noise(place, 5.0, 5.0, Roughness=0.65)
        _give(nodes, shader, Base_Color=nodes.mix(nodes.ramp(worn, 0.35, 0.8), _rgba(colour, 0.75),
                                                  _rgba(colour, 1.35)),
              Roughness=nodes.ramp(worn, 0.3, 0.8, 0.34, 0.52), Specular_IOR_Level=0.45)
        _bump(nodes, shader, cells, 0.0008, 0.5)
    return make


def _metal(colour: Colour, rough: float, *, hammered: float = 0.0) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        smudges = nodes.noise(place, 6.0, 4.0)
        _give(nodes, shader, Metallic=1.0, Roughness=nodes.ramp(smudges, 0.3, 0.8, rough * 0.8, min(rough * 1.35, 1.0)))
        if hammered:
            _bump(nodes, shader, nodes.noise(place, 45.0, 2.0), 0.002 * hammered)
        _ = colour  # the base colour is the material's own
    return make


def _glazed(rough: float = 0.08) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        _give(nodes, shader, Roughness=rough, Coat_Weight=0.4, Coat_Roughness=0.04)
    return make


def _glass(tint: Colour, dark: float = 0.0) -> Recipe:
    """Thin glass: what is behind it shows straight through and light passes, so it adds no noise."""
    def make(nodes: Nodes, shader: Any) -> None:
        links = nodes.tree.links
        clear = nodes.add("ShaderNodeBsdfTransparent", {"Color": _rgba(tint)})
        shine = nodes.add("ShaderNodeBsdfAnisotropic", {"Color": (1.0, 1.0, 1.0, 1.0), "Roughness": 0.03})
        edge = nodes.add("ShaderNodeFresnel", {"IOR": 1.45}).outputs[0]
        seen = nodes.add("ShaderNodeLightPath").outputs["Is Camera Ray"]
        both = nodes.add("ShaderNodeMixShader", {0: nodes.math('MULTIPLY', nodes.math('ADD', edge, dark), seen),
                                                 1: clear.outputs[0], 2: shine.outputs[0]})
        output = next(node for node in nodes.tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial")
        _ = links.new(both.outputs[0], output.inputs["Surface"])
        nodes.tree.nodes.remove(shader)
    return make


def _mirror() -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        _give(nodes, shader, Metallic=1.0, Roughness=0.02)
    return make


def _boards(light: Colour, dark: Colour, width: float, length: float, rough: float, *, old: float = 0.0) -> Recipe:
    """Floor boards along U, each of its own tone, their joints staggered."""
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        laid = nodes.add("ShaderNodeTexBrick", {
            "Vector": place, "Color1": (0.0, 0.0, 0.0, 1.0), "Color2": (1.0, 1.0, 1.0, 1.0),
            "Mortar": (0.5, 0.5, 0.5, 1.0),
            "Scale": 1.0, "Mortar Size": 0.0012 + 0.003 * old, "Mortar Smooth": 0.2, "Bias": 0.0, "Brick Width": length,
            "Row Height": width}, offset=0.37, offset_frequency=2, squash=1.0)
        board = nodes.add("ShaderNodeSeparateColor", {"Color": laid.outputs["Color"]}).outputs[0]
        moved = nodes.vector('ADD', place, nodes.add("ShaderNodeCombineXYZ", {
            "X": nodes.math('MULTIPLY', board, 37.0), "Y": nodes.math('MULTIPLY', board, 13.0)}).outputs[0])
        colour, pores = _grain(nodes, moved, light, dark)
        colour = nodes.mix(nodes.ramp(board, 0.0, 1.0, 0.0, 0.5 + 0.3 * old), colour, _rgba(dark, 0.8))
        gap = laid.outputs["Fac"]
        height = nodes.math('SUBTRACT', nodes.math('MULTIPLY', pores, 0.15), gap)
        if old:
            wear = nodes.noise(place, 3.0, 6.0, Roughness=0.7)
            colour = nodes.mix(nodes.ramp(wear, 0.45, 0.8, 0.0, old), colour, _rgba(dark, 0.35))
            height = nodes.math('ADD', height, nodes.math('MULTIPLY', wear, old))
        _give(nodes, shader, Base_Color=nodes.mix(gap, colour, _rgba(dark, 0.12)),
              Roughness=nodes.ramp(pores, 0.3, 0.8, rough - 0.05, rough + 0.12))
        _bump(nodes, shader, height, 0.0016)
    return make


def _tiles(colour: Colour, second: Colour, grout: Colour, width: float, height: float, *, offset: float = 0.0,
           rough: float = 0.16, joint: float = 0.0035, uneven: float = 0.0, checker: bool = False) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        if uneven:
            wander = nodes.noise(place, 3.2, 3.0, "Color")
            wander = nodes.vector('SUBTRACT', wander, (0.5, 0.5, 0.5))
            place = nodes.vector('ADD', place, nodes.vector('SCALE', wander, scale=uneven))
        laid = nodes.add("ShaderNodeTexBrick", {
            "Vector": place, "Color1": _rgba(colour), "Color2": _rgba(second), "Mortar": _rgba(grout), "Scale": 1.0,
            "Mortar Size": joint, "Mortar Smooth": 0.1 + 6.0 * uneven, "Bias": 0.0, "Brick Width": width,
            "Row Height": height}, offset=offset, offset_frequency=2, squash=1.0)
        shade = laid.outputs["Color"]
        gap = laid.outputs["Fac"]
        if checker:
            squares = nodes.add("ShaderNodeTexChecker", {"Vector": place, "Color1": _rgba(colour),
                                                         "Color2": _rgba(second),
                                                        "Scale": 1.0 / width}).outputs["Color"]
            shade = nodes.mix(gap, squares, _rgba(grout))
        height_of = nodes.math('SUBTRACT', 1.0, gap)
        if uneven:
            rough_stone = nodes.noise(place, 9.0, 6.0, Roughness=0.65)
            shade = nodes.mix(nodes.ramp(rough_stone, 0.3, 0.8, 0.0, 0.65), shade, _rgba(second, 0.55))
            height_of = nodes.math('ADD', height_of, nodes.math('MULTIPLY', rough_stone, 0.9))
        _give(nodes, shader, Base_Color=shade, Roughness=nodes.ramp(gap, 0.0, 1.0, rough, 0.85))
        _bump(nodes, shader, height_of, 0.0015 + 0.12 * uneven, 0.7)
    return make


def _paper(colour: Colour, stripe: Colour, width: float = 0.12) -> Recipe:
    """Wallpaper: stripes, and a sprig in every other one."""
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        split = nodes.add("ShaderNodeSeparateXYZ", {0: place})
        across = nodes.math('DIVIDE', split.outputs[0], width)
        band = nodes.math('PINGPONG', across, 1.0)
        striped = nodes.mix(nodes.math('GREATER_THAN', band, 0.5), _rgba(colour), _rgba(stripe))
        row = nodes.math('SUBTRACT', nodes.math('FRACT', nodes.math('DIVIDE', split.outputs[1], 1.6 * width)), 0.5)
        x = nodes.math('SUBTRACT', nodes.math('PINGPONG', nodes.math('ADD', across, 1.0), 1.0), 0.0)
        petal = nodes.math('ADD', nodes.math('MULTIPLY', nodes.math('POWER', x, 2.0), 9.0),
                           nodes.math('MULTIPLY', nodes.math('POWER', nodes.math('ABSOLUTE', row), 1.4), 7.0))
        striped = nodes.mix(nodes.math('LESS_THAN', petal, 0.42), striped, _rgba(stripe, 0.8))
        _give(nodes, shader, Base_Color=striped, Roughness=0.75)
        _bump(nodes, shader, nodes.noise(place, 60.0, 2.0), 0.0003, 0.3)
    return make


def _marble(colour: Colour, vein: Colour) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        cloud = nodes.noise(place, 2.2, 6.0, "Color", Roughness=0.6)
        bent = nodes.vector('ADD', place, nodes.vector('SCALE', cloud, scale=0.9))
        lines = nodes.math('ABSOLUTE', nodes.math('SUBTRACT', nodes.noise(bent, 2.4, 5.0), 0.5))
        _give(nodes, shader, Base_Color=nodes.mix(nodes.ramp(lines, 0.0, 0.05, 0.85, 0.0), _rgba(colour), _rgba(vein)),
              Roughness=0.14)
    return make


def _concrete(colour: Colour) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        cloud, fine = nodes.noise(place, 1.3, 7.0, Roughness=0.62), nodes.noise(place, 55.0, 3.0)
        _give(nodes, shader, Base_Color=nodes.mix(nodes.ramp(cloud, 0.3, 0.72), _rgba(colour, 0.72),
                                                  _rgba(colour, 1.18)),
              Roughness=nodes.ramp(cloud, 0.3, 0.8, 0.5, 0.75))
        _bump(nodes, shader, fine, 0.0008, 0.4)
    return make


def _rug(ground: Colour, figure: Colour, border: Colour, plain: bool = False) -> Recipe:
    """A rug: UVs run 0 to its width and depth in metres from one corner; its size is on the object (``agent_rug``)."""
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        size = nodes.add("ShaderNodeAttribute", attribute_type='OBJECT', attribute_name="agent_rug").outputs["Vector"]
        half = nodes.vector('SCALE', size, scale=0.5)
        off = nodes.vector('ABSOLUTE', nodes.vector('SUBTRACT', place, half))
        gap = nodes.add("ShaderNodeSeparateXYZ", {0: nodes.vector('SUBTRACT', half, off)})
        edge = nodes.math('MINIMUM', gap.outputs[0], gap.outputs[1])
        if plain:
            shade = nodes.mix(nodes.math('LESS_THAN', nodes.math('ABSOLUTE', nodes.math('SUBTRACT', edge, 0.14)),
                                         0.025),
                              _rgba(ground), _rgba(figure))
        else:
            split = nodes.add("ShaderNodeSeparateXYZ", {0: off})
            cell = 0.34
            u, v = (nodes.math('PINGPONG', nodes.math('DIVIDE', split.outputs[k], cell), 0.5) for k in (0, 1))
            diamond = nodes.math('ADD', u, v)
            rings = nodes.math('GREATER_THAN', nodes.math('FRACT', nodes.math('MULTIPLY', diamond, 3.0)), 0.55)
            shade = nodes.mix(rings, _rgba(ground), _rgba(figure))
            shade = nodes.mix(nodes.math('LESS_THAN', diamond, 0.2), shade, _rgba(border))
            band = nodes.math('LESS_THAN', edge, 0.2)
            teeth = nodes.math('GREATER_THAN', nodes.math('FRACT', nodes.math('MULTIPLY', nodes.math(
                'ADD', split.outputs[0], split.outputs[1]), 9.0)), 0.5)
            inside = nodes.math('GREATER_THAN', edge, 0.07)
            shade = nodes.mix(band, shade, nodes.mix(nodes.math('MULTIPLY', teeth, inside), _rgba(border), _rgba(figure)))
        pile = nodes.noise(place, 260.0, 2.0)
        _give(nodes, shader, Base_Color=nodes.mix(nodes.math('MULTIPLY', pile, 0.35), shade, _rgba(ground, 0.35)),
              Roughness=0.96,
              Sheen_Weight=0.4)
        _bump(nodes, shader, pile, 0.003, 0.6)
    return make


def _coloured(rough: float = 0.7) -> Recipe:
    """Each part's own colour (``Colour`` on its corners)."""
    def make(nodes: Nodes, shader: Any) -> None:
        _give(nodes, shader, Base_Color=nodes.attribute("Colour"), Roughness=rough)
        _bump(nodes, shader, nodes.noise(_uv(nodes), 120.0, 2.0), 0.0003, 0.3)
    return make


def _picture() -> Recipe:
    """A painting, another in every frame: hills under a sky, or blocks of colour."""
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        chance = nodes.add("ShaderNodeObjectInfo").outputs["Random"]
        shift = nodes.add("ShaderNodeCombineXYZ", {"X": nodes.math('MULTIPLY', chance, 71.0),
                                                   "Z": nodes.math('MULTIPLY', chance, 13.0)})
        split = nodes.add("ShaderNodeSeparateXYZ", {0: place})
        moved = nodes.vector('ADD', place, shift.outputs[0])
        hue = nodes.math('FRACT', nodes.math('MULTIPLY', chance, 7.31))

        def tone(turn: float, strong: float, bright: float) -> Any:
            return nodes.add("ShaderNodeCombineColor", {0: nodes.math('FRACT', nodes.math('ADD', hue, turn)), 1: strong,
                                                        2: bright},
                             mode='HSV').outputs[0]

        up = split.outputs[1]
        shade = nodes.mix(nodes.ramp(up, 0.3, 1.0), tone(0.08, 0.35, 0.8), tone(0.5, 0.45, 0.55))
        for k, (level, rough, strong, bright) in enumerate((
                (0.55, 0.32, 0.4, 0.42), (0.38, 0.4, 0.5, 0.3), (0.2, 0.3, 0.55, 0.16))):
            line = nodes.noise(nodes.add("ShaderNodeCombineXYZ", {
                "X": nodes.math('ADD', split.outputs[0], nodes.math('MULTIPLY', chance, 90.0 + 31.0 * k))}).outputs[0],
                               2.6, 4.0)
            top = nodes.math('ADD', level, nodes.math('MULTIPLY', nodes.math('SUBTRACT', line, 0.5), rough * 1.6))
            shade = nodes.mix(nodes.math('LESS_THAN', up, top), shade, tone(0.3 + 0.06 * k, strong, bright))
        blocks = nodes.add("ShaderNodeTexVoronoi", {"Vector": moved, "Scale": 2.6, "Randomness": 0.85},
                           distance='CHEBYCHEV').outputs["Color"]
        level = nodes.add("ShaderNodeSeparateColor", {0: blocks})
        turned = nodes.math('ADD', hue, nodes.math('MULTIPLY', level.outputs[0], 0.35))
        flat = nodes.add("ShaderNodeCombineColor", {
            0: nodes.math('FRACT', turned), 1: nodes.ramp(level.outputs[1], 0.0, 1.0, 0.15, 0.7),
            2: nodes.ramp(level.outputs[2], 0.0, 1.0, 0.1, 0.8)}, mode='HSV').outputs[0]
        kind = nodes.math('GREATER_THAN', nodes.math('FRACT', nodes.math('MULTIPLY', chance, 17.7)), 0.55)
        _give(nodes, shader, Base_Color=nodes.mix(kind, shade, flat), Roughness=0.55)
        _bump(nodes, shader, nodes.noise(moved, 40.0, 4.0), 0.0006, 0.5)
    return make


def _shade(colour: Colour, strength: float) -> Recipe:
    """Lit cloth or milk glass: a lamp's shade, which lets most of the light inside it out."""
    def make(nodes: Nodes, shader: Any) -> None:
        weave = nodes.noise(_scaled(nodes, _uv(nodes), 30.0, 300.0), 1.0, 2.0)
        glow = nodes.mix(nodes.math('MULTIPLY', weave, 0.4), _rgba(colour), _rgba(colour, 0.6))
        _give(nodes, shader, Roughness=0.9, Emission_Color=glow,
              Emission_Strength=strength)
        output = next(node for node in nodes.tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial")
        light = nodes.add("ShaderNodeLightPath").outputs["Is Shadow Ray"]
        through = nodes.add("ShaderNodeBsdfTransparent", {"Color": (1.0, 0.93, 0.82, 1.0)})
        both = nodes.add("ShaderNodeMixShader", {0: nodes.math('MULTIPLY', light, 0.7), 1: shader.outputs[0],
                                                 2: through.outputs[0]})
        _ = nodes.tree.links.new(both.outputs[0], output.inputs["Surface"])
    return make


def _glow(strength: float) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        colour = tuple(shader.inputs["Base Color"].default_value)
        _give(nodes, shader, Emission_Color=colour, Emission_Strength=strength)
    return make


def _leaf(colour: Colour) -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        place = _uv(nodes)
        chance = nodes.add("ShaderNodeNewGeometry").outputs["Random Per Island"]
        tone = nodes.mix(chance, _rgba(colour, 0.7), _rgba((colour[0] * 1.6, colour[1] * 1.25, colour[2]), 1.0))
        _give(nodes, shader, Base_Color=nodes.mix(nodes.ramp(nodes.noise(place, 14.0, 3.0), 0.3, 0.8, 0.0, 0.4),
                                                  tone, _rgba(colour, 0.5)),
              Roughness=0.45, Subsurface_Weight=0.1, Subsurface_Radius=(0.01, 0.02, 0.005))
    return make


def _tatami() -> Recipe:
    def make(nodes: Nodes, shader: Any) -> None:
        rush = nodes.noise(_scaled(nodes, _uv(nodes), 4.0, 320.0), 1.0, 2.0)
        _give(nodes, shader, Base_Color=nodes.mix(nodes.ramp(rush, 0.3, 0.75), (0.5, 0.5, 0.26, 1.0),
                                                  (0.34, 0.33, 0.15, 1.0)), Roughness=0.85)
        _bump(nodes, shader, rush, 0.0012)
    return make


@dataclass(frozen=True)
class _Look:
    label: str
    colour: Colour
    rough: float
    recipe: Recipe


def _l(label: str, colour: Colour, recipe: Recipe, rough: float = 0.6) -> _Look:
    return _Look(label, colour, rough, recipe)


_OAK: Colour = (0.42, 0.26, 0.13)
_WALNUT: Colour = (0.19, 0.095, 0.045)
_OLD: Colour = (0.2, 0.115, 0.055)
_GREY: Colour = (0.26, 0.255, 0.25)

#: Every look, by name: what it is called in the file, its colour in a solid view, and how it is made.
LOOKS: dict[str, _Look] = {
    # Woods and paints.
    "OAK": _l("Oak", _OAK, _wood(_OAK, (0.25, 0.135, 0.06))),
    "BIRCH": _l("Birch", (0.6, 0.44, 0.28), _wood((0.6, 0.44, 0.28), (0.44, 0.29, 0.16))),
    "PINE": _l("Pine", (0.52, 0.31, 0.13), _wood((0.52, 0.31, 0.13), (0.33, 0.16, 0.055))),
    "WALNUT": _l("Walnut", _WALNUT, _wood(_WALNUT, (0.075, 0.034, 0.016), 0.36)),
    "MAHOGANY": _l("Mahogany", (0.2, 0.055, 0.026), _wood((0.2, 0.055, 0.026), (0.075, 0.017, 0.01), 0.24)),
    "OLD_OAK": _l("Old Oak", _OLD, _wood(_OLD, (0.075, 0.038, 0.018), 0.6, 0.6)),
    "OLD_PINE": _l("Old Pine", (0.33, 0.2, 0.1), _wood((0.33, 0.2, 0.1), (0.14, 0.075, 0.034), 0.66, 0.6)),
    "BLACK_WOOD": _l("Black Wood", (0.02, 0.018, 0.017), _wood((0.026, 0.023, 0.021), (0.01, 0.009, 0.009), 0.4)),
    "WHITE_LACQUER": _l("White Lacquer", (0.78, 0.77, 0.74), _paint((0.78, 0.77, 0.74), 0.25)),
    "SAGE_LACQUER": _l("Sage Lacquer", (0.2, 0.27, 0.2), _paint((0.2, 0.27, 0.2), 0.32)),
    "NAVY_LACQUER": _l("Navy Lacquer", (0.03, 0.055, 0.1), _paint((0.03, 0.055, 0.1), 0.3)),
    "CREAM_LACQUER": _l("Cream Lacquer", (0.72, 0.64, 0.47), _paint((0.72, 0.64, 0.47), 0.36)),
    "GREY_LACQUER": _l("Grey Lacquer", (0.12, 0.125, 0.13), _paint((0.12, 0.125, 0.13), 0.38)),
    # Cloth and leather.
    "LINEN": _l("Linen", (0.6, 0.53, 0.42), _cloth((0.6, 0.53, 0.42))),
    "WHITE_COTTON": _l("White Cotton", (0.76, 0.75, 0.72), _cloth((0.76, 0.75, 0.72), 700.0, 0.2)),
    "GREY_WOOL": _l("Grey Wool", _GREY, _cloth(_GREY, 300.0)),
    "CHARCOAL_WOOL": _l("Charcoal Wool", (0.055, 0.058, 0.064), _cloth((0.055, 0.058, 0.064), 300.0)),
    "MUSTARD_WOOL": _l("Mustard Wool", (0.55, 0.27, 0.03), _cloth((0.55, 0.27, 0.03), 300.0)),
    "TEAL_WOOL": _l("Teal Wool", (0.03, 0.17, 0.19), _cloth((0.03, 0.17, 0.19), 300.0)),
    "RUST_WOOL": _l("Rust Wool", (0.42, 0.105, 0.035), _cloth((0.42, 0.105, 0.035), 300.0)),
    "BLUE_COTTON": _l("Blue Cotton", (0.12, 0.2, 0.33), _cloth((0.12, 0.2, 0.33), 600.0, 0.2)),
    "HOMESPUN": _l("Homespun", (0.34, 0.24, 0.14), _cloth((0.34, 0.24, 0.14), 170.0)),
    "RED_HOMESPUN": _l("Red Homespun", (0.3, 0.05, 0.03), _cloth((0.3, 0.05, 0.03), 170.0)),
    "GREEN_HOMESPUN": _l("Green Homespun", (0.09, 0.13, 0.05), _cloth((0.09, 0.13, 0.05), 170.0)),
    "GREEN_VELVET": _l("Green Velvet", (0.02, 0.085, 0.045), _velvet((0.02, 0.085, 0.045))),
    "RED_VELVET": _l("Red Velvet", (0.21, 0.012, 0.018), _velvet((0.21, 0.012, 0.018))),
    "BLUE_VELVET": _l("Blue Velvet", (0.02, 0.045, 0.14), _velvet((0.02, 0.045, 0.14))),
    "GOLD_VELVET": _l("Gold Velvet", (0.4, 0.22, 0.05), _velvet((0.4, 0.22, 0.05))),
    "TAN_LEATHER": _l("Tan Leather", (0.32, 0.13, 0.045), _leather((0.32, 0.13, 0.045))),
    "BROWN_LEATHER": _l("Brown Leather", (0.1, 0.042, 0.02), _leather((0.1, 0.042, 0.02))),
    "BLACK_LEATHER": _l("Black Leather", (0.016, 0.015, 0.015), _leather((0.018, 0.016, 0.016))),
    # Metals and glass.
    "BLACK_STEEL": _l("Black Steel", (0.03, 0.031, 0.034), _metal((0.03, 0.031, 0.034), 0.5)),
    "STEEL": _l("Steel", (0.55, 0.56, 0.57), _metal((0.55, 0.56, 0.57), 0.3)),
    "CHROME": _l("Chrome", (0.8, 0.8, 0.81), _metal((0.8, 0.8, 0.81), 0.08)),
    "BRASS": _l("Brass", (0.66, 0.42, 0.14), _metal((0.66, 0.42, 0.14), 0.24)),
    "COPPER": _l("Copper", (0.72, 0.3, 0.16), _metal((0.72, 0.3, 0.16), 0.26)),
    "IRON": _l("Wrought Iron", (0.055, 0.052, 0.05), _metal((0.055, 0.052, 0.05), 0.62, hammered=1.0)),
    "GLASS": _l("Clear Glass", (0.8, 0.86, 0.88), _glass((0.97, 0.985, 0.98)), 0.05),
    "GREEN_GLASS": _l("Green Glass", (0.05, 0.16, 0.06), _glass((0.16, 0.42, 0.2), 0.12), 0.05),
    "AMBER_GLASS": _l("Amber Glass", (0.3, 0.1, 0.015), _glass((0.62, 0.26, 0.05), 0.12), 0.05),
    "MIRROR": _l("Mirror", (0.86, 0.88, 0.88), _mirror(), 0.02),
    # Walls and ceilings.
    "WHITE_PAINT": _l("White Wall", (0.74, 0.73, 0.7), _paint((0.74, 0.73, 0.7), 0.8)),
    "SAGE_PAINT": _l("Sage Wall", (0.36, 0.42, 0.33), _paint((0.36, 0.42, 0.33), 0.8)),
    "BLUE_PAINT": _l("Blue Wall", (0.18, 0.27, 0.35), _paint((0.18, 0.27, 0.35), 0.8)),
    "CLAY_PAINT": _l("Clay Wall", (0.55, 0.34, 0.24), _paint((0.55, 0.34, 0.24), 0.8)),
    "LIME_PLASTER": _l("Lime Plaster", (0.66, 0.58, 0.45), _paint((0.66, 0.58, 0.45), 0.9, plaster=0.6)),
    "GREEN_PAPER": _l("Green Wallpaper", (0.15, 0.22, 0.15), _paper((0.15, 0.22, 0.15), (0.2, 0.28, 0.19))),
    "RED_PAPER": _l("Red Wallpaper", (0.28, 0.055, 0.045), _paper((0.28, 0.055, 0.045), (0.35, 0.09, 0.065))),
    "CREAM_PAPER": _l("Cream Wallpaper", (0.62, 0.52, 0.36), _paper((0.62, 0.52, 0.36), (0.7, 0.61, 0.45))),
    "BLUE_PAPER": _l("Blue Wallpaper", (0.11, 0.17, 0.24), _paper((0.11, 0.17, 0.24), (0.16, 0.23, 0.31))),
    "BRICK": _l("Brick Wall", (0.34, 0.12, 0.07), _tiles((0.36, 0.125, 0.07), (0.22, 0.075, 0.045), (0.36, 0.33, 0.29),
                                                         0.23, 0.075,
                                                      offset=0.5, rough=0.85, joint=0.006, uneven=0.02)),
    "RUBBLE": _l("Stone Wall", (0.24, 0.22, 0.19), _tiles((0.29, 0.265, 0.23), (0.17, 0.155, 0.135), (0.1, 0.09, 0.075),
                                                          0.46, 0.22,
                                                    offset=0.42, rough=0.88, joint=0.014, uneven=0.09)),
    "CONCRETE": _l("Concrete", (0.33, 0.325, 0.315), _concrete((0.33, 0.325, 0.315))),
    "WHITE_TILE": _l("White Tiles", (0.74, 0.75, 0.74), _tiles(
        (0.76, 0.77, 0.76), (0.7, 0.71, 0.7), (0.42, 0.42, 0.4), 0.2, 0.1, offset=0.5)),
    "GREEN_TILE": _l("Green Tiles", (0.09, 0.2, 0.16), _tiles(
        (0.09, 0.2, 0.16), (0.06, 0.15, 0.12), (0.4, 0.4, 0.37), 0.15, 0.15)),
    "GLAZED_TILE": _l("Blue Tiles", (0.1, 0.18, 0.3), _tiles(
        (0.1, 0.18, 0.3), (0.06, 0.12, 0.23), (0.5, 0.48, 0.43), 0.12, 0.12)),
    # Floors.
    "OAK_FLOOR": _l("Oak Floor", (0.36, 0.22, 0.11), _boards((0.4, 0.25, 0.125), (0.22, 0.12, 0.055), 0.14, 1.7, 0.4)),
    "PALE_FLOOR": _l("Pale Floor", (0.5, 0.38, 0.25), _boards(
        (0.54, 0.41, 0.27), (0.38, 0.27, 0.165), 0.18, 1.9, 0.45)),
    "DARK_FLOOR": _l("Dark Floor", (0.12, 0.06, 0.03), _boards(
        (0.15, 0.075, 0.036), (0.06, 0.028, 0.014), 0.1, 1.2, 0.3)),
    "OLD_FLOOR": _l("Old Floor", (0.21, 0.13, 0.07), _boards(
        (0.26, 0.16, 0.085), (0.1, 0.055, 0.028), 0.22, 2.4, 0.66, old=0.6)),
    "STONE_FLOOR": _l("Flagstones", (0.27, 0.25, 0.22), _tiles(
        (0.31, 0.29, 0.255), (0.2, 0.185, 0.16), (0.09, 0.08, 0.07), 0.62, 0.42, offset=0.38, rough=0.7, joint=0.01,
        uneven=0.05)),
    "CHECKER_FLOOR": _l("Checkered Tiles", (0.4, 0.39, 0.37), _tiles(
        (0.72, 0.7, 0.65), (0.025, 0.026, 0.028), (0.25, 0.24, 0.22), 0.3, 0.3, rough=0.14, joint=0.003,
        checker=True)),
    "GREY_TILE_FLOOR": _l("Grey Tiles", (0.4, 0.4, 0.39), _tiles(
        (0.42, 0.42, 0.41), (0.35, 0.35, 0.34), (0.24, 0.24, 0.23), 0.6, 0.3, offset=0.5, rough=0.32)),
    "TERRACOTTA_FLOOR": _l("Terracotta Tiles", (0.42, 0.17, 0.09), _tiles(
        (0.45, 0.185, 0.095), (0.33, 0.12, 0.06), (0.42, 0.36, 0.28), 0.25, 0.25, rough=0.55, joint=0.007)),
    "TATAMI": _l("Tatami", (0.45, 0.44, 0.23), _tatami()),
    # Tops.
    "MARBLE": _l("Marble", (0.74, 0.73, 0.71), _marble((0.76, 0.75, 0.73), (0.32, 0.32, 0.33)), 0.14),
    "DARK_STONE": _l("Dark Stone", (0.04, 0.042, 0.045), _marble((0.035, 0.037, 0.04), (0.17, 0.17, 0.165)), 0.16),
    # Odds and ends.
    "CERAMIC": _l("White Ceramic", (0.8, 0.8, 0.78), _glazed(), 0.08),
    "STONEWARE": _l("Stoneware", (0.28, 0.24, 0.19), _glazed(0.4), 0.4),
    "BLUE_CERAMIC": _l("Blue Ceramic", (0.05, 0.11, 0.24), _glazed(), 0.08),
    "TERRACOTTA": _l("Terracotta", (0.42, 0.16, 0.08), _paint((0.42, 0.16, 0.08), 0.8)),
    "COLOURED": _l("Many Colours", (0.4, 0.33, 0.27), _coloured()),
    "PAGES": _l("Pages", (0.7, 0.63, 0.5), _paint((0.7, 0.63, 0.5), 0.9)),
    "PICTURE": _l("Painting", (0.32, 0.36, 0.38), _picture()),
    "LEAF": _l("House Plant", (0.05, 0.14, 0.035), _leaf((0.05, 0.14, 0.035))),
    "SOIL": _l("Potting Soil", (0.045, 0.028, 0.018), _paint((0.045, 0.028, 0.018), 1.0, plaster=0.8)),
    "WAX": _l("Wax", (0.78, 0.7, 0.53), _glazed(0.45), 0.45),
    "PLASTIC": _l("Black Plastic", (0.018, 0.018, 0.02), _glazed(0.35), 0.35),
    "RUBBER": _l("Rubber", (0.03, 0.03, 0.032), _paint((0.03, 0.03, 0.032), 0.9)),
    "SCREEN": _l("Screen", (0.008, 0.009, 0.012), _glazed(0.12), 0.12),
    "BLACKBOARD": _l("Blackboard", (0.03, 0.06, 0.045), _paint((0.03, 0.06, 0.045), 0.85, plaster=0.5)),
    "FOOD": _l("Food", (0.5, 0.3, 0.12), _coloured(0.45)),
    "EMBERS": _l("Embers", (1.0, 0.25, 0.04), _glow(6.0)),
    "FLAME": _l("Flame", (1.0, 0.52, 0.16), _glow(26.0)),
    "BULB": _l("Bulb", (1.0, 0.82, 0.58), _glow(14.0)),
    "SHADE": _l("Lampshade", (0.86, 0.7, 0.48), _shade((1.0, 0.72, 0.42), 1.6)),
    "PAPER_SHADE": _l("Paper Lantern", (0.88, 0.8, 0.64), _shade((1.0, 0.82, 0.58), 1.4)),
    "UNLIT_SHADE": _l("Lampshade Off", (0.72, 0.62, 0.46), _cloth((0.72, 0.62, 0.46), 500.0, 0.1)),
    "UNLIT_BULB": _l("Bulb Off", (0.8, 0.79, 0.75), _glazed(0.2), 0.2),
    "WICK": _l("Wick", (0.02, 0.018, 0.016), _paint((0.02, 0.018, 0.016), 0.9)),
    # Rugs.
    "RED_RUG": _l("Red Rug", (0.25, 0.035, 0.03), _rug((0.25, 0.035, 0.03), (0.55, 0.38, 0.2), (0.03, 0.045, 0.1))),
    "BLUE_RUG": _l("Blue Rug", (0.05, 0.09, 0.17), _rug((0.05, 0.09, 0.17), (0.55, 0.46, 0.33), (0.2, 0.05, 0.04))),
    "GREY_RUG": _l("Grey Rug", (0.42, 0.41, 0.39), _rug((0.44, 0.43, 0.41), (0.13, 0.13, 0.135), (0.3, 0.3, 0.3),
                                                        plain=True)),
    "CREAM_RUG": _l("Cream Rug", (0.63, 0.57, 0.46), _rug((0.65, 0.59, 0.48), (0.3, 0.2, 0.12), (0.5, 0.4, 0.3),
                                                          plain=True)),
    "WOVEN_RUG": _l("Woven Rug", (0.3, 0.17, 0.08), _rug((0.3, 0.17, 0.08), (0.12, 0.05, 0.03), (0.45, 0.33, 0.18))),
}


def _seen_through(nodes: Nodes, above: bool) -> None:
    """Let the camera see through a surface from behind, or from anywhere above it; light still stops at it."""
    output = next(node for node in nodes.tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial")
    before = output.inputs["Surface"].links[0].from_socket
    camera = nodes.add("ShaderNodeLightPath").outputs["Is Camera Ray"]
    where = nodes.add("ShaderNodeNewGeometry")
    behind = where.outputs["Backfacing"]
    if above:
        behind = nodes.math('GREATER_THAN', nodes.add("ShaderNodeSeparateXYZ",
                                                      {0: where.outputs["Incoming"]}).outputs[2], 0.0)
    both = nodes.add("ShaderNodeMixShader", {0: nodes.math('MULTIPLY', camera, behind), 1: before,
                                             2: nodes.add("ShaderNodeBsdfTransparent").outputs[0]})
    _ = nodes.tree.links.new(both.outputs[0], output.inputs["Surface"])


def look(name: str, *, see_in: str = "") -> bpy.types.Material:
    """
    A look's material: the file's own where it has one, else made.

    :param see_in: For what is round a room looked into from outside: ``BEHIND`` is one that cannot be seen
        from behind (its walls), ``ABOVE`` one that cannot be seen from above (its beams).
    :raises ValueError: For an unknown look.
    """
    kind = LOOKS.get(name)
    if kind is None:
        raise ValueError(f"look: unknown {name!r}{suggest(name, LOOKS)}; looks: {', '.join(LOOKS)}")
    mark = f"{name}/{see_in}" if see_in else name
    for found in bpy.data.materials:
        if found.library is None and found.get(_MARK) == mark:
            return found
    made, nodes, shader = material(f"{kind.label} (Unseen from {'Behind' if see_in == 'BEHIND' else 'Above'})" if see_in
                                   else kind.label, kind.colour, kind.rough)
    del made[TAG]  # not a landscape's
    made[_MARK] = mark
    kind.recipe(nodes, shader)
    if see_in:
        _seen_through(nodes, see_in == "ABOVE")
        made.use_backface_culling = see_in == "BEHIND"
    if name in ("GLASS", "GREEN_GLASS", "AMBER_GLASS"):
        made.diffuse_color = (*kind.colour, 0.3 if name == "GLASS" else 0.6)
        made.surface_render_method = 'BLENDED'
    return made


@dataclass(frozen=True)
class Style:
    """
    How a style's furniture is shaped and what it is made in.

    :ivar legs: ``TAPER``, ``TURNED``, ``PLANK`` or ``STEEL``.
    :ivar soft: How rounded its upholstery is, 0 to 1.
    :ivar bevel: How far its boards' edges are broken, in metres.
    :ivar heavy: How thick its boards are, 1 being usual.
    :ivar schemes: What each part is made in, a choice of several.
    """

    label: str
    legs: str
    soft: float
    bevel: float
    heavy: float
    schemes: tuple[Mapping[str, str], ...]


def _scheme(base: Mapping[str, str], **other: str) -> dict[str, str]:
    return {**base, **other}


_MODERN = {"wood": "OAK", "wood2": "WHITE_LACQUER", "fabric": "GREY_WOOL", "accent": "MUSTARD_WOOL",
           "bed": "WHITE_COTTON",
           "blanket": "TEAL_WOOL", "curtain": "LINEN", "rug": "GREY_RUG", "leather": "TAN_LEATHER",
           "metal": "BLACK_STEEL",
           "tap": "CHROME", "wall": "WHITE_PAINT", "trim": "WHITE_LACQUER", "floor": "OAK_FLOOR",
           "ceiling": "WHITE_PAINT",
           "door": "WHITE_LACQUER", "cabinet": "WHITE_LACQUER", "top": "MARBLE", "pot": "CERAMIC",
           "wet_wall": "WHITE_TILE",
           "wet_floor": "GREY_TILE_FLOOR", "dish": "CERAMIC", "frame": "BLACK_WOOD"}
_CLASSIC = {"wood": "MAHOGANY", "wood2": "WALNUT", "fabric": "GREEN_VELVET", "accent": "GOLD_VELVET",
            "bed": "WHITE_COTTON",
            "blanket": "RED_VELVET", "curtain": "RED_VELVET", "rug": "RED_RUG", "leather": "BROWN_LEATHER",
            "metal": "BRASS",
            "tap": "BRASS", "wall": "GREEN_PAPER", "trim": "WALNUT", "floor": "DARK_FLOOR", "ceiling": "WHITE_PAINT",
            "door": "WALNUT", "cabinet": "CREAM_LACQUER", "top": "MARBLE", "pot": "BLUE_CERAMIC",
            "wet_wall": "GREEN_TILE",
            "wet_floor": "CHECKER_FLOOR", "dish": "CERAMIC", "frame": "BRASS"}
_RUSTIC = {"wood": "OLD_OAK", "wood2": "OLD_PINE", "fabric": "HOMESPUN", "accent": "RED_HOMESPUN", "bed": "LINEN",
           "blanket": "RED_HOMESPUN", "curtain": "HOMESPUN", "rug": "WOVEN_RUG", "leather": "BROWN_LEATHER",
           "metal": "IRON",
           "tap": "COPPER", "wall": "LIME_PLASTER", "trim": "OLD_OAK", "floor": "OLD_FLOOR", "ceiling": "LIME_PLASTER",
           "door": "OLD_OAK", "cabinet": "OLD_PINE", "top": "OLD_OAK", "pot": "TERRACOTTA", "wet_wall": "LIME_PLASTER",
           "wet_floor": "STONE_FLOOR", "dish": "STONEWARE", "frame": "OLD_OAK"}
_INDUSTRIAL = {"wood": "OLD_PINE", "wood2": "GREY_LACQUER", "fabric": "CHARCOAL_WOOL", "accent": "RUST_WOOL",
               "bed": "LINEN",
               "blanket": "CHARCOAL_WOOL", "curtain": "CHARCOAL_WOOL", "rug": "GREY_RUG", "leather": "BROWN_LEATHER",
               "metal": "BLACK_STEEL", "tap": "BRASS", "wall": "BRICK", "trim": "GREY_LACQUER", "floor": "CONCRETE",
               "ceiling": "CONCRETE", "door": "BLACK_STEEL", "cabinet": "GREY_LACQUER", "top": "STEEL",
               "pot": "CONCRETE",
               "wet_wall": "WHITE_TILE", "wet_floor": "CONCRETE", "dish": "STONEWARE", "frame": "BLACK_STEEL"}

#: The styles a room or a piece of furniture comes in.
STYLES: dict[str, Style] = {
    "MODERN": Style("Modern", "TAPER", 0.45, 0.003, 1.0, (
        _MODERN,
        _scheme(_MODERN, fabric="LINEN", accent="RUST_WOOL", blanket="RUST_WOOL", wall="SAGE_PAINT", rug="CREAM_RUG",
                wood="WALNUT",
                cabinet="SAGE_LACQUER", top="DARK_STONE", curtain="WHITE_COTTON"),
        _scheme(_MODERN, fabric="TEAL_WOOL", accent="MUSTARD_WOOL", blanket="GREY_WOOL", wall="WHITE_PAINT",
                rug="CREAM_RUG",
                wood="BIRCH", floor="PALE_FLOOR", cabinet="NAVY_LACQUER", curtain="GREY_WOOL"),
        _scheme(_MODERN, fabric="GREY_WOOL", accent="BLUE_COTTON", blanket="BLUE_COTTON", wall="BLUE_PAINT",
                wood="BIRCH",
                floor="PALE_FLOOR", cabinet="GREY_LACQUER", rug="CREAM_RUG", wet_wall="GLAZED_TILE"))),
    "CLASSIC": Style("Classic", "TURNED", 0.7, 0.006, 1.15, (
        _CLASSIC,
        _scheme(_CLASSIC, fabric="RED_VELVET", accent="GOLD_VELVET", blanket="GREEN_VELVET", curtain="GREEN_VELVET",
                wall="CREAM_PAPER",
                rug="BLUE_RUG", cabinet="WHITE_LACQUER", wet_wall="WHITE_TILE"),
        _scheme(_CLASSIC, fabric="BLUE_VELVET", blanket="BLUE_VELVET", curtain="GOLD_VELVET", wall="RED_PAPER",
                wood="WALNUT",
                cabinet="SAGE_LACQUER", wet_wall="WHITE_TILE"),
        _scheme(_CLASSIC, fabric="BROWN_LEATHER", accent="GREEN_VELVET", blanket="GOLD_VELVET", curtain="GREEN_VELVET",
                wall="BLUE_PAPER",
                rug="BLUE_RUG", cabinet="NAVY_LACQUER"))),
    "RUSTIC": Style("Rustic", "PLANK", 0.6, 0.009, 1.5, (
        _RUSTIC,
        _scheme(_RUSTIC, accent="GREEN_HOMESPUN", blanket="GREEN_HOMESPUN", wall="RUBBLE", floor="STONE_FLOOR"),
        _scheme(_RUSTIC, wood="OLD_PINE", wood2="OLD_OAK", floor="STONE_FLOOR", blanket="BLUE_COTTON",
                accent="BLUE_COTTON"))),
    "INDUSTRIAL": Style("Industrial", "STEEL", 0.4, 0.002, 1.1, (
        _INDUSTRIAL,
        _scheme(_INDUSTRIAL, fabric="BROWN_LEATHER", accent="MUSTARD_WOOL", wall="CONCRETE", floor="OLD_FLOOR",
                rug="CREAM_RUG",
                wood="OLD_OAK"),
        _scheme(_INDUSTRIAL, fabric="TAN_LEATHER", accent="TEAL_WOOL", blanket="TEAL_WOOL", floor="DARK_FLOOR",
                rug="CREAM_RUG",
                cabinet="OLD_PINE"))),
}


def palette(style: str, seed: int = 0) -> dict[str, str]:
    """
    What each part of a room is made in: one of the style's schemes, picked by ``seed`` (0 is the first).

    :raises ValueError: For an unknown style.
    """
    if style not in STYLES:
        raise ValueError(f"style: unknown {style!r}{suggest(str(style), STYLES)}; styles: {', '.join(STYLES)}")
    schemes = STYLES[style].schemes
    return dict(schemes[0 if seed == 0 else random.Random(seed).randrange(len(schemes))])
