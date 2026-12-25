# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
How each kind of material is made: one node group for a kind, with its settings as inputs, so that moving a
slider changes a number and nothing has to be built or compiled again.

A builder gives ``Color``, ``Roughness``, ``Metallic``, ``Height`` (metres), ``Low`` (1 in gaps and cracks, where
water and moss gather) and ``Coat``, and any other input of the Principled BSDF by its name.
"""

from __future__ import annotations

__all__ = ("SWITCHES", "kind_group")

from collections.abc import Callable, Mapping
from typing import Any

import bpy

from .._materials import KINDS
from .._settings import Setting, Value
from ._nodes import Group, Input, group

#: What a choice sets that is no setting: setting -> choice -> input -> value.
SWITCHES: dict[str, dict[str, dict[str, Any]]] = {
    "along": {"X": {"Along": (1.0, 0.0, 0.0)}, "Y": {"Along": (0.0, 1.0, 0.0)}, "Z": {"Along": (0.0, 0.0, 1.0)}},
    "pattern": {"PLAIN": {"Stripes": 0.0, "Cross": 0.0}, "STRIPES": {"Stripes": 1.0, "Cross": 0.0},
                "CHECKS": {"Stripes": 1.0, "Cross": 1.0}},
}
_STEEL = (0.42, 0.41, 0.4)
_RUST_DARK, _RUST = (0.055, 0.016, 0.008), (0.3, 0.085, 0.02)


def _metal(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, edges: Any) -> dict[str, Any]:
    broad, fine = g.clouds(point, 2.6, 7.0, 0.62), g.clouds(point, 21.0, 6.0, 0.6)
    lines = g.noise(g.scaled(point, 5.0, 5.0, 850.0), 1.0, 2.0)
    scratch = g.scratches(point, s("scratches"))
    beaten = g.cells(g.bent(point, 6.0, 0.02), 16.0, 'SMOOTH_F1')
    bright = g.times(edges, s("worn"), g.blend(fine, 0.6, 1.0))
    spots = g.add_up(g.times(broad, 0.6), g.times(fine, 0.4))
    rust = g.times(g.cover(spots, s("tarnish"), 0.14), g.rest(bright))
    clean = g.colour(bright, g.shade(s("colour"), g.blend(g.times(s("worn"), broad), 1.0, 0.45)),
                     g.shade(s("colour"), 1.2))
    rough = g.add_up(s("roughness"), g.times(g.less(broad, 0.5), g.blend(s("worn"), 0.08, 0.34)),
                     g.times(scratch, 0.16),
                     g.times(g.less(lines, 0.5), s("brushed"), 0.9), g.times(bright, -0.08))
    turned = g.shade(s("tarnish_colour"), g.times(g.blend(fine, 0.35, 1.1), g.blend(broad, 0.55, 1.15)))
    height = g.add_up(g.times(g.math('POWER', beaten, 2.0), s("hammered"), 0.03), g.times(lines, s("brushed"), 0.00006),
                      g.times(scratch, -0.00006), g.times(rust, g.add_up(0.0003, g.times(fine, 0.0012))))
    return {"Color": g.colour(rust, clean, turned), "Roughness": g.blend(rust, rough, g.blend(fine, 0.95, 0.7)),
            "Metallic": g.rest(g.times(rust, 0.95)), "Height": height, "Low": g.times(rust, 0.25)}


def _painted(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, edges: Any) -> dict[str, Any]:
    broad, fine = g.clouds(point, 3.2, 8.0, 0.66), g.clouds(point, 24.0, 5.0, 0.6)
    scratch = g.scratches(point, s("scratches"))
    ground = g.add_up(g.times(broad, 0.42), g.times(fine, 0.12))
    off = g.math('MULTIPLY', s("worn"), 1.12, clamp=True)
    value = g.add_up(ground, g.times(edges, 0.46))
    chip = g.math('MAXIMUM', g.cover(value, off, 0.03), g.times(scratch, s("worn"), 0.8))
    bare = g.cover(ground, off, 0.03)
    halo = g.times(g.cover(value, g.add_up(off, 0.1), 0.18), s("tarnish"))
    runs = g.times(g.ramp(g.noise(g.scaled(point, 13.0, 13.0, 0.9), 1.0, 4.0), 0.42, 0.72), halo, 1.3)
    rust = g.times(chip, g.cover(g.clouds(point, 9.0, 5.0, 0.65), g.math('MULTIPLY', s("tarnish"), 1.35, clamp=True),
                                 0.25))
    brown = g.colour(fine, _RUST_DARK, _RUST)
    paint = g.shade(s("colour"), g.blend(g.times(broad, s("worn")), 1.0, 0.72))
    paint = g.colour(g.math('MULTIPLY', g.math('MAXIMUM', runs, g.times(halo, 0.55)), 1.0, clamp=True), paint, brown)
    metal = g.colour(rust, g.shade(_STEEL, g.blend(fine, 0.7, 1.1)), brown)
    rough = g.add_up(s("roughness"), g.times(scratch, 0.15), g.times(s("worn"), broad, 0.2), g.times(halo, 0.3))
    height = g.add_up(g.times(g.rest(bare), 0.00035), g.times(g.noise(point, 260.0, 1.0), 0.00002),
                      g.times(bare, fine, s("tarnish"), 0.0011))
    return {"Color": g.colour(chip, paint, metal), "Roughness": g.blend(chip, rough, g.blend(rust, 0.42, 0.9)),
            "Metallic": g.times(chip, g.rest(rust)), "Height": height, "Low": g.times(chip, 0.35)}




def _grain(g: Group, point: Any, along: Any) -> tuple[Any, Any, Any]:
    """Wood with its heart along a way: its rings, its pores and its broad changes, each 0 to 1."""
    run = g.dot(point, along)
    squashed = g.vector('SUBTRACT', point, g.vector('SCALE', along, scale=g.times(run, 0.93)))
    across = g.vector('SUBTRACT', squashed, g.vector('SCALE', along, scale=g.times(run, 0.05)))
    out = g.length(g.vector('ADD', g.bent(across, 3.0, 0.035), (0.09, 0.13, 0.11)))
    turn = g.add_up(g.times(out, 95.0), g.times(g.noise(across, 9.0, 2.0), 1.6))
    # Pale wood of spring, darkening slowly to the hard line of summer's end.
    ring = g.math('FRACT', turn)
    rings = g.times(g.math('POWER', ring, 1.7), g.ramp(ring, 0.9, 1.0, 1.0, 0.0))
    pores = g.ramp(g.noise(g.vector('SUBTRACT', squashed, g.vector('SCALE', along, scale=g.times(run, 0.055))), 420.0,
                           2.0),
                   0.42, 0.7)
    return rings, pores, g.clouds(across, 5.0, 3.0)


def _wood(g: Group, s: Callable[[str], Any], point: Any, along: Any, edges: Any, tone: Any = 0.5) -> dict[str, Any]:
    rings, pores, broad = _grain(g, point, along)
    grain = s("grain")
    share = g.times(grain, g.add_up(g.times(rings, 1.05), g.times(pores, 0.42), g.times(broad, 0.35)))
    colour = g.shade(g.colour(g.math('MULTIPLY', share, 1.0, clamp=True), s("colour"), s("dark")),
                     g.blend(tone, 0.72, 1.28))
    rubbed = g.cover(g.add_up(g.times(edges, 0.5), g.times(g.clouds(point, 6.0, 5.0, 0.65), 0.5)), s("worn"), 0.3)
    pale = g.colour(0.45, g.shade(s("colour"), 1.25), (0.34, 0.31, 0.27))
    colour = g.colour(g.times(rubbed, 0.6), colour, g.shade(pale, g.blend(g.times(share, 1.0), 1.0, 0.55)))
    varnish = g.times(s("varnish"), g.rest(g.times(rubbed, 0.85)))
    deep = g.blend(s("worn"), 0.00008, 0.0007)
    return {"Color": colour, "Metallic": 0.0, "Coat": g.times(varnish, 0.7),
            "Roughness": g.add_up(g.blend(varnish, 0.62, 0.3), g.times(pores, 0.12)),
            "Height": g.times(g.add_up(g.times(rings, 0.6), pores), g.times(deep, -1.0)), "Low": g.times(pores, 0.12)}


def _solid_wood(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, edges: Any) -> dict[str, Any]:
    return _wood(g, s, point, g.get("Along"), edges)


def _planks(g: Group, s: Callable[[str], Any], _point: Any, flat: Any, _edges: Any) -> dict[str, Any]:
    board, near, _ = g.laid(flat, s("length"), s("width"), 2)
    one, two, three = g.random(board)
    u, v, _ = g.split(flat)
    place = g.xyz(g.add_up(u, g.times(one, 37.0)), g.add_up(v, g.times(two, 1.7)), g.times(three, 0.3))
    tone = g.add_up(0.5, g.times(g.less(three, 0.5), s("vary"), 1.3))
    made = _wood(g, s, place, (1.0, 0.0, 0.0), 0.0, tone)
    half = g.times(s("gap"), 0.5)
    ragged = g.times(g.less(g.noise(g.scaled(place, 6.0, 60.0, 1.0), 1.0, 3.0), 0.5), s("worn"), 0.004)
    solid = _step(g, g.add_up(near, ragged), half, 0.0018)
    split = g.times(g.cover(g.noise(g.scaled(place, 1.3, 75.0, 1.0), 1.0, 3.0), g.times(s("worn"), 0.36), 0.03), solid)
    dark = g.math('MAXIMUM', g.rest(solid), g.times(split, 0.85))
    height = g.add_up(made["Height"], g.times(solid, 0.004), g.times(split, -0.002),
                      g.times(one, s("vary"), solid, 0.0012), g.times(_step(g, near, half, 0.006), 0.001))
    return {**made, "Color": g.colour(dark, made["Color"], g.shade(s("dark"), 0.12)), "Height": height,
            "Roughness": g.blend(dark, made["Roughness"], 0.95), "Coat": g.times(made["Coat"], g.rest(dark)),
            "Low": g.math('MAXIMUM', made["Low"], dark)}


def _step(g: Group, near: Any, start: Any, over: Any) -> Any:
    """0 up to a distance from an edge, 1 from a little beyond it."""
    return g.add("ShaderNodeMapRange", {"Value": near, "From Min": start, "From Max": g.add_up(start, over)},
                 interpolation_type='SMOOTHSTEP').outputs["Result"]


def _stone(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    cloud, fine = g.clouds(point, 1.6, 5.0, 0.62), g.clouds(point, 30.0, 4.0, 0.7)
    beds = g.noise(g.vector('MULTIPLY', g.bent(point, 0.8, 0.12), (0.7, 0.7, 13.0)), 1.0, 5.0, Roughness=0.62)
    beds = g.ramp(beds, 0.32, 0.68)
    specks = g.cells(point, 230.0, output="Color")
    dot, _, tint = g.split(specks)
    crack = g.cracks(point, 1.7, s("cracks"))
    raw = g.rest(s("polish"))
    share = g.blend(s("layers"), g.add_up(g.times(cloud, 0.65), g.times(fine, 0.25)), beds)
    colour = g.colour(share, s("colour"), s("dark"))
    flecked = g.colour(g.math('GREATER_THAN', dot, 0.55), s("dark"), g.shade(s("colour"), g.blend(tint, 0.9, 1.7)))
    colour = g.colour(g.times(s("speckle"), 0.75), colour, flecked)
    height = g.add_up(g.times(cloud, 0.045), g.times(fine, 0.004), g.times(beds, s("layers"), 0.03),
                      g.times(crack, -0.012))
    rough = g.blend(s("polish"), g.blend(fine, 0.72, 0.92), 0.08)
    return {"Color": g.colour(g.times(crack, 0.75), colour, g.shade(s("dark"), 0.3)), "Metallic": 0.0,
            "Roughness": g.math('MAXIMUM', rough, g.times(crack, 0.8)),
            "Height": g.times(height, g.blend(raw, 0.0, 1.0)),
            "Low": g.math('MAXIMUM', crack, g.times(g.rest(cloud), raw, 0.4))}


def _marble(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    cloud = g.clouds(point, 1.4, 7.0, 0.6)
    lines = []
    for scale, width, by in ((1.1, 0.045, 0.45), (2.7, 0.022, 0.2)):
        off = g.math('ABSOLUTE', g.less(g.noise(g.bent(point, 1.3 * scale, by), scale, 5.0, Roughness=0.55), 0.5))
        lines.append(g.ramp(off, 0.0, width, 1.0, 0.0))
    vein = g.math('MAXIMUM', lines[0], g.times(lines[1], 0.6))
    vein = g.times(vein, g.cover(g.clouds(point, 1.7, 2.0), g.add_up(s("veins"), 0.1), 0.6))
    share = g.math('MULTIPLY', g.add_up(vein, g.times(cloud, 0.14)), g.times(s("veins"), 1.6), clamp=True)
    return {"Color": g.colour(share, s("colour"), s("vein")), "Roughness": g.add_up(s("roughness"),
                                                                                    g.times(vein, 0.05)),
            "Metallic": 0.0, "Height": 0.0, "Low": 0.0, "Subsurface Weight": 0.08}


def _bricks(g: Group, s: Callable[[str], Any], _point: Any, flat: Any, _edges: Any) -> dict[str, Any]:
    fine, rough = g.clouds(flat, 60.0, 5.0, 0.65), g.clouds(flat, 16.0, 4.0, 0.6)
    brick, near, _ = g.laid(g.bent(flat, 5.0, 0.0022), s("width"), s("height"), 0.5)
    one, two, three = g.random(brick)
    bitten = g.times(g.math('POWER', rough, 2.5), s("worn"), 0.022)
    solid = _step(g, g.less(near, bitten), g.times(s("gap"), 0.5), 0.0025)
    colour = g.colour(g.times(g.math('GREATER_THAN', one, 0.6), s("vary")), s("colour"), s("second"))
    colour = g.shade(colour, g.add_up(1.0, g.times(g.less(two, 0.5), s("vary"), 0.8), g.times(g.less(fine, 0.5), 0.35)))
    pits = g.times(g.cover(g.noise(flat, 85.0, 2.0), g.add_up(0.3, g.times(s("worn"), 0.16)), 0.05), solid)
    mortar = g.shade(s("mortar"), g.blend(fine, 0.75, 1.1))
    height = g.add_up(g.times(solid, 0.0065), g.times(three, solid, s("vary"), 0.003), g.times(fine, 0.0012),
                      g.times(pits, -0.0025))
    return {"Color": g.colour(solid, mortar, g.shade(colour, g.blend(pits, 1.0, 0.5))), "Metallic": 0.0,
            "Roughness": g.blend(fine, 0.78, 0.94), "Height": height, "Low": g.math('MAXIMUM', g.rest(solid),
                                                                                    g.times(pits, 0.6))}


def _cobbles(g: Group, s: Callable[[str], Any], _point: Any, flat: Any, _edges: Any) -> dict[str, Any]:
    fine = g.clouds(flat, 42.0, 5.0, 0.65)
    scale = g.math('DIVIDE', 1.0, s("width"))
    place = g.bent(flat, 9.0, 0.007)
    near = g.cells(place, scale, 'DISTANCE_TO_EDGE', flat=True, randomness=0.75)
    one, two, _ = g.split(g.cells(place, scale, output="Color", flat=True, randomness=0.75))
    start = g.times(s("gap"), 0.16)
    solid = _step(g, near, start, 0.05)
    dome = g.math('POWER', g.math('MULTIPLY', g.less(near, start), 2.6, clamp=True), 0.5)
    colour = g.colour(g.times(g.math('GREATER_THAN', one, 0.5), s("vary")), s("colour"), s("second"))
    colour = g.shade(colour, g.add_up(1.0, g.times(g.less(two, 0.5), s("vary"), 0.9), g.times(g.less(fine, 0.5), 0.5)))
    earth = g.shade(s("mortar"), g.blend(fine, 0.5, 1.4))
    height = g.add_up(g.times(dome, s("round"), s("width"), 0.24), g.times(solid, 0.006),
                      g.times(one, s("vary"), solid, 0.008),
                      g.times(fine, 0.0016))
    return {"Color": g.colour(solid, earth, colour), "Roughness": g.blend(solid, 0.95, g.blend(fine, 0.6, 0.82)),
            "Metallic": 0.0, "Height": height, "Low": g.rest(g.times(solid, g.blend(dome, 0.6, 1.0)))}


def _tiles(g: Group, s: Callable[[str], Any], _point: Any, flat: Any, _edges: Any) -> dict[str, Any]:
    tile, near, row = g.laid(flat, s("width"), s("height"))
    one, two, three = g.random(tile)
    column, _, _ = g.split(tile)
    other = g.math('FLOORED_MODULO', g.add_up(column, row), 2.0)
    half = g.times(s("gap"), 0.5)
    solid = _step(g, near, half, 0.0012)
    colour = g.shade(g.colour(other, s("colour"), s("second")), g.add_up(1.0, g.times(g.less(one, 0.5), s("vary"),
                                                                                      0.5)))
    grain = g.clouds(flat, 70.0, 4.0)
    u, v, _ = g.split(flat)
    tilt = g.add_up(g.times(g.less(two, 0.5), u), g.times(g.less(three, 0.5), v))
    height = g.add_up(g.times(solid, 0.0012), g.times(_step(g, near, half, 0.006), 0.0009),
                      g.times(tilt, s("vary"), 0.02),
                      g.times(g.noise(flat, 11.0, 1.0), solid, 0.0009))
    return {"Color": g.colour(solid, g.shade(s("mortar"), g.blend(grain, 0.7, 1.1)), colour), "Metallic": 0.0,
            "Roughness": g.blend(solid, 0.9, g.add_up(s("roughness"), g.times(one, s("vary"), 0.12))),
            "Height": height, "Low": g.rest(solid)}


def _concrete(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    cloud, fine = g.clouds(point, 1.3, 7.0, 0.62), g.clouds(point, 55.0, 3.0, 0.65)
    runs = g.ramp(g.noise(g.scaled(point, 6.0, 6.0, 0.7), 1.0, 6.0), 0.5, 0.8)
    stain = g.times(g.add_up(g.times(cloud, 0.8), g.times(runs, 0.35)), s("stains"))
    bubbles = g.cells(point, 26.0)
    pick, _, _ = g.split(g.cells(point, 26.0, output="Color"))
    hole = g.times(g.ramp(g.math('DIVIDE', bubbles, g.blend(pick, 0.08, 0.5)), 0.7, 1.0, 1.0, 0.0),
                   g.math('LESS_THAN', pick, g.times(s("holes"), 0.55)))
    crack = g.cracks(point, 0.8, s("cracks"), 0.012)
    low = g.math('MAXIMUM', hole, crack)
    colour = g.shade(s("colour"), g.add_up(1.06, g.times(stain, -0.6), g.times(fine, -0.12)))
    height = g.add_up(g.times(fine, 0.0006), g.times(hole, -0.005), g.times(crack, -0.006))
    return {"Color": g.shade(colour, g.blend(low, 1.0, 0.3)), "Metallic": 0.0,
            "Roughness": g.add_up(s("roughness"), g.times(g.less(cloud, 0.5), 0.16)), "Height": height, "Low": low}


def _plaster(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    cloud, fine = g.clouds(point, 1.8, 6.0, 0.6), g.clouds(point, 70.0, 3.0, 0.65)
    strokes = g.noise(g.bent(point, 2.5, 0.14), 6.5, 1.0)
    value = g.clouds(point, 2.1, 7.0, 0.62)
    gone = g.cover(value, g.times(s("worn"), 0.95), 0.015)
    lifting = g.times(g.cover(value, g.add_up(g.times(s("worn"), 0.95), 0.06), 0.07), g.rest(gone))
    crack = g.times(g.cracks(point, 1.5, s("cracks"), 0.012), g.rest(gone))
    face = g.shade(s("colour"), g.add_up(0.93, g.times(cloud, 0.14), g.times(lifting, 0.12)))
    under = g.shade(s("second"), g.blend(fine, 0.6, 1.3))
    height = g.add_up(g.times(g.rest(gone), 0.0045), g.times(strokes, s("trowel"), g.rest(gone), 0.02),
                      g.times(lifting, 0.0015),
                      g.times(crack, -0.003), g.times(fine, g.blend(gone, 0.0003, 0.0022)))
    return {"Color": g.colour(g.times(crack, 0.7), g.colour(gone, face, under), g.shade(s("second"), 0.4)),
            "Metallic": 0.0, "Roughness": g.blend(gone, 0.82, 0.95), "Height": height,
            "Low": g.math('MAXIMUM', crack, g.times(gone, 0.55))}


def _near(g: Group, size: Any) -> Any:
    """1 close by, 0 from where something of a size is smaller than a pixel: it would only shimmer there."""
    away = g.math('DIVIDE', g.add("ShaderNodeCameraData").outputs["View Distance"], size)
    return g.ramp(away, 350.0, 1100.0, 1.0, 0.0)


def _fabric(g: Group, s: Callable[[str], Any], _point: Any, flat: Any, _edges: Any) -> dict[str, Any]:
    u, v, _ = g.split(g.bent(flat, 20.0, 0.0006))
    ways = [g.math('DIVIDE', way, s("thread")) for way in (u, v)]
    over = g.math('FLOORED_MODULO', g.add_up(*(g.math('FLOOR', way) for way in ways)), 2.0)
    rounds = [g.times(g.math('PINGPONG', way, 0.5), 2.0) for way in ways]
    weave = g.blend(over, *rounds)
    close = _near(g, g.times(s("thread"), 1.0))
    stripes = [g.math('LESS_THAN', g.math('FLOORED_MODULO', g.math('DIVIDE', way, s("width")), 2.0), 1.0)
               for way in (u, v)]
    first, second = (g.times(stripe, g.get(name)) for stripe, name in zip(stripes, ("Stripes", "Cross"), strict=True))
    share = g.math('DIVIDE', g.add_up(first, second), g.math('MAXIMUM', g.add_up(g.get("Stripes"), g.get("Cross")),
                                                             1.0))
    faded = g.times(g.clouds(flat, 3.0, 6.0, 0.62), s("worn"))
    colour = g.colour(share, s("colour"), s("second"))
    slubs = g.noise(g.scaled(flat, 9.0, 600.0, 1.0), 1.0, 2.0)
    colour = g.shade(colour, g.add_up(0.86, g.times(slubs, 0.28), g.times(weave, close, 0.35), g.times(close, -0.18)))
    colour = g.colour(g.times(faded, 0.5), colour, g.shade(colour, 1.9))
    return {"Color": colour, "Roughness": 0.9, "Metallic": 0.0, "Height": g.times(weave, close, s("thread"), 0.4),
            "Low": g.times(g.rest(weave), 0.2), "Sheen Weight": g.times(s("fuzz"), 0.8)}


def _leather(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, edges: Any) -> dict[str, Any]:
    scale = g.math('DIVIDE', 1.0, s("pore"))
    grain = g.ramp(g.cells(point, scale, 'DISTANCE_TO_EDGE'), 0.0, 0.22)
    cloud = g.clouds(point, 5.0, 5.0, 0.6)
    fold = g.math('ABSOLUTE', g.less(g.noise(g.bent(point, 4.0, 0.05), 7.0, 3.0), 0.5))
    crease = g.times(g.ramp(fold, 0.0, 0.035, 1.0, 0.0), s("creases"), g.cover(cloud, 0.6, 0.5))
    rubbed = g.cover(g.add_up(g.times(edges, 0.55), g.times(cloud, 0.45)), g.times(s("worn"), 0.9), 0.35)
    colour = g.shade(s("colour"), g.add_up(0.8, g.times(cloud, 0.35), g.times(grain, 0.12), g.times(crease, -0.45)))
    colour = g.colour(g.times(rubbed, 0.6), colour, g.colour(0.25, g.shade(s("colour"), 2.4), (0.45, 0.3, 0.18)))
    height = g.add_up(g.times(grain, _near(g, s("pore")), s("pore"), 0.055), g.times(crease, -0.0016),
                      g.times(cloud, 0.001))
    return {"Color": colour, "Metallic": 0.0, "Height": height, "Low": g.math('MAXIMUM', crease,
                                                                              g.times(g.rest(grain), 0.2)),
            "Roughness": g.add_up(s("roughness"), g.times(rubbed, 0.2), g.times(g.less(cloud, 0.5), -0.14))}


def _plastic(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    scratch = g.scratches(point, s("scratches"))
    grain = g.noise(point, 750.0, 1.0)
    height = g.add_up(g.times(grain, s("texture"), 0.0006), g.times(scratch, -0.00006))
    return {"Color": g.colour(g.times(scratch, 0.25), s("colour"), (0.6, 0.6, 0.6)), "Metallic": 0.0, "Height": height,
            "Low": 0.0, "Roughness": g.add_up(s("roughness"), g.times(scratch, 0.2),
                                              g.times(g.less(g.clouds(point, 7.0, 4.0), 0.5), 0.05))}


def _glass(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    return {"Color": s("colour"), "Roughness": s("roughness"), "Metallic": 0.0, "Low": 0.0,
            "Height": g.times(g.noise(point, 9.0, 1.0), s("waves"), 0.006), "Transmission Weight": 1.0}


def _ice(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    cloud, fine = g.clouds(point, 2.4, 4.0, 0.6), g.clouds(point, 60.0, 2.0, 0.7)
    crack = g.cracks(point, 1.4, s("cracks"), 0.018)
    white = g.math('MAXIMUM', g.times(crack, 0.85), g.times(g.cover(cloud, s("frost"), 0.5), g.blend(fine, 0.6, 1.0)))
    return {"Color": g.colour(white, s("colour"), (0.88, 0.93, 0.96)), "Roughness": g.blend(white, 0.04, 0.6),
            "Metallic": 0.0, "Height": g.add_up(g.times(cloud, 0.012), g.times(white, fine, 0.0012),
                                                g.times(crack, -0.0015)),
            "Low": crack, "Transmission Weight": g.times(g.rest(white), 0.75)}


def _earth(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    cloud, fine = g.clouds(point, 2.0, 4.0, 0.62), g.clouds(point, 45.0, 3.0, 0.7)
    lump = g.clouds(point, 11.0, 3.0, 0.6)
    near = g.cells(point, 17.0, 'DISTANCE_TO_EDGE')
    one, two, _ = g.split(g.cells(point, 17.0, output="Color"))
    stone = g.times(_step(g, near, g.blend(two, 0.06, 0.24), 0.05),
                    g.math('LESS_THAN', one, g.times(s("stones"), 0.55)),
                    g.math('CEIL', s("stones")))
    plates = g.cells(g.bent(point, 5.0, 0.025), 6.0, 'DISTANCE_TO_EDGE')
    crack = g.times(g.ramp(plates, 0.0, 0.075, 1.0, 0.0), g.cover(g.clouds(point, 1.1, 2.0), s("cracks"), 0.3))
    colour = g.colour(g.add_up(g.times(cloud, 0.5), g.times(fine, 0.4)), s("colour"), s("dark"))
    grey = g.shade(g.colour(two, (0.13, 0.12, 0.11), (0.3, 0.27, 0.23)), g.blend(fine, 0.8, 1.15))
    colour = g.colour(crack, g.colour(stone, colour, grey), g.shade(s("dark"), 0.35))
    height = g.add_up(g.times(cloud, 0.02), g.times(lump, s("lumps"), 0.022), g.times(fine, 0.003),
                      g.times(stone, 0.009),
                      g.times(crack, -0.02), g.times(g.ramp(plates, 0.0, 0.3), s("cracks"), 0.006))
    return {"Color": colour, "Roughness": g.blend(stone, 0.95, 0.7), "Metallic": 0.0, "Height": height,
            "Low": g.math('MAXIMUM', crack, g.times(g.rest(g.add_up(g.times(cloud, 0.5), g.times(lump, 0.5))),
                                                    g.rest(stone)))}


def _sand(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    scale = g.math('DIVIDE', 1.0, s("width"))
    place = g.vector('SCALE', point, scale=scale)
    x, _, _ = g.split(g.vector('ADD', place, g.vector('SCALE', g.noise(g.scaled(place, 0.16, 0.09, 0.16), 1.0, 3.0,
                                                                       "Color"),
                                                      scale=7.0)))
    wave = g.math('FRACT', x)
    crest = g.math('MINIMUM', g.math('DIVIDE', wave, 0.68), g.math('DIVIDE', g.rest(wave), 0.32))
    crest = g.ramp(crest, 0.0, 1.0)
    grains = g.noise(point, 900.0, 1.0)
    cloud = g.clouds(point, 1.2, 5.0)
    ripple = g.times(crest, s("ripples"), g.blend(cloud, 0.45, 1.0))
    colour = g.shade(s("colour"), g.add_up(0.75, g.times(grains, 0.4), g.times(ripple, 0.16), g.times(cloud, -0.08)))
    return {"Color": colour, "Roughness": 0.93, "Metallic": 0.0, "Low": g.times(g.rest(crest), s("ripples")),
            "Height": g.add_up(g.times(ripple, s("width"), 0.11), g.times(grains, 0.0005), g.times(cloud, 0.012))}


def _lava(g: Group, s: Callable[[str], Any], point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    place = g.bent(point, 1.8, 0.17, 3.0)
    near = g.cells(place, 2.6, 'DISTANCE_TO_EDGE')
    cloud, fine = g.clouds(point, 1.7, 2.0), g.clouds(point, 24.0, 4.0, 0.68)
    wide = g.add_up(0.02, g.times(g.rest(s("crust")), g.blend(cloud, 0.1, 0.55)))
    crust = _step(g, g.add_up(near, g.times(g.less(fine, 0.5), 0.05)), g.times(wide, 0.3), wide)
    heat = g.math('POWER', g.rest(crust), 2.6)
    glow = g.colour(g.ramp(heat, 0.6, 1.0, 0.0, 0.7), s("colour"), g.colour(0.35, s("colour"), (1.0, 0.6, 0.08)))
    return {"Color": g.shade(s("dark"), g.blend(fine, 0.6, 1.8)), "Roughness": g.blend(fine, 0.6, 0.95),
            "Metallic": 0.0,
            "Height": g.add_up(g.times(crust, 0.03), g.times(fine, crust, 0.02)), "Low": g.rest(crust),
            "Emission Color": glow, "Emission Strength": g.times(heat, s("glow"))}


def _photo(g: Group, s: Callable[[str], Any], _point: Any, _flat: Any, _edges: Any) -> dict[str, Any]:
    picture, raised = g.get("Picture"), g.get("Picture Height")
    height = g.blend(s("inverted"), raised, g.rest(raised))
    light = g.add("ShaderNodeRGBToBW", {0: picture}).outputs[0]
    rough = g.add_up(s("roughness"), g.times(g.less(g.math('MULTIPLY', light, 1.6, clamp=True), 0.5), s("shine"),
                                             -0.55))
    return {"Color": g.mix(1.0, picture, s("tint"), 'MULTIPLY'), "Metallic": s("metallic"),
            "Roughness": g.math('MULTIPLY', rough, 1.0, clamp=True), "Height": g.times(height, s("width"), 0.02),
            "Low": g.rest(height)}


_BUILD: dict[str, Any] = {
    "METAL": _metal, "PAINTED_METAL": _painted, "WOOD": _solid_wood, "PLANKS": _planks, "STONE": _stone,
    "MARBLE": _marble, "BRICKS": _bricks, "COBBLES": _cobbles, "TILES": _tiles, "CONCRETE": _concrete,
    "PLASTER": _plaster, "FABRIC": _fabric, "LEATHER": _leather, "PLASTIC": _plastic, "GLASS": _glass, "ICE": _ice,
    "EARTH": _earth, "SAND": _sand, "LAVA": _lava, "PHOTO": _photo,
}


def _input(setting: Setting) -> Input:
    default: Value = setting.default
    return Input(setting.label, default, setting.low, setting.high, setting.note,
                 subtype='DISTANCE' if setting.metres else 'FACTOR' if setting.high == 1.0 else 'NONE')


def kind_group(kind: str) -> bpy.types.NodeTree:
    """The node group of a kind, with an input for each of its settings that is no choice."""
    table = KINDS[kind]
    labels = {setting.key: setting.label for setting in table.settings}
    inputs = [_input(setting) for setting in table.settings if not isinstance(setting.default, str)
              and setting.key != "edge"]
    for setting in table.settings:
        for name, value in next(iter(SWITCHES.get(setting.key, {}).values()), {}).items():
            inputs.append(Input(name, value, kind="VECTOR" if isinstance(value, tuple) else ""))
    if kind == "PHOTO":
        inputs += [Input("Picture", (0.5, 0.5, 0.5)), Input("Picture Height", 0.5)]
    inputs += [Input("Point", (0.0, 0.0, 0.0), kind="VECTOR"), Input("Flat", (0.0, 0.0, 0.0), kind="VECTOR"),
               Input("Edges")]

    def build(g: Group) -> Mapping[str, Any]:
        made = _BUILD[kind](g, lambda key: g.get(labels[key]), g.get("Point"), g.get("Flat"), g.get("Edges"))
        return {"Coat": 0.0, **made}

    return group(table.label, inputs, build)
