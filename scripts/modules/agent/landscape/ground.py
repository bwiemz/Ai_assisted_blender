# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The land itself: crags on its steeps, its mesh coloured by its biomes, and its material."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from ..terrain import Heightfield, _fbm, _smoothstep, to_mesh  # pyright: ignore[reportPrivateUsage]
from ._make import Nodes, material, set_attribute
from .biomes import Cover
from .seasons import WARMTH, snowed, weather

__all__ = (
    "COLOUR",
    "crags",
    "grain",
    "ground_material",
    "mesh",
    "seasoned",
)

#: The mesh's colour attribute: linear RGB of the ground, and in its alpha how much of it is rock.
COLOUR = "ground_colour"


def crags(hf: Heightfield, amount: float = 1.0, seed: int = 0) -> Heightfield:
    """
    Break up the steeps, which erosion leaves smooth: ribs and gullies down them, and ledges where
    harder beds stand out.

    :param amount: 0 for none, 1 for what the relief of the land suggests.
    """
    shape = hf.data.shape
    side = max(shape)
    if amount <= 0.0 or side < 64:
        return hf
    cell = np.float32(hf.cell_size)
    # The lie of the steeps, not of each bump on them.
    broad = hf.data
    for _ in range(3):
        broad = _blurred(broad)
    grad_y, grad_x = np.gradient(broad, cell)
    slope = np.hypot(grad_x, grad_y)
    steep = _smoothstep(0.4, 1.0, slope)  # 22 to 45 degrees
    relief = hf.height_range[1] - hf.height_range[0]
    # Buttresses with gullies between them, each split again into ribs. Sharp crests: 1 - |noise|.
    out = hf.data.copy()
    for step, (across, share) in enumerate(((12, 1.0), (28, 0.5), (64, 0.25))):
        if across * 4 > side:
            break
        noise = _fbm(side, across, 3, seed + 701 + step, roughness=0.5)[:shape[0], :shape[1]]
        crest = 1.0 - 0.62 * np.abs(noise - noise.mean()) / max(float(noise.std()), 1e-6)
        high = min(0.11 * relief, 0.35 * side * hf.cell_size / across) * share * amount
        out += np.float32(high) * steep * (np.maximum(crest, -0.4) - 0.5)
    # Ledges, here and there: heights drawn toward the tops of the harder beds.
    thick = np.float32(max(0.085 * relief, 4.0 * hf.cell_size))
    bed = out / thick + 3.0 * _fbm(side, 3, 4, seed + 711)[:shape[0], :shape[1]]
    within = bed - np.floor(bed)
    where = _smoothstep(0.45, 0.62, _fbm(side, 6, 3, seed + 712)[:shape[0], :shape[1]])
    out += thick * np.float32(0.5 * min(amount, 1.5)) * steep * where * (_smoothstep(0.3, 0.8, within) - within)
    return Heightfield(out.astype(np.float32), hf.cell_size)


def _blurred(values: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """The mean of each 3 x 3 cells."""
    padded = np.pad(values, 1, mode="edge")
    rows = padded[:-2] + padded[1:-1] + padded[2:]
    return ((rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]) / 9.0).astype(np.float32)


def grain(nodes: Nodes, place: Any, rock: Any) -> tuple[Any, Any]:
    """
    The ground's finer grain than its mesh holds, as sockets: what to multiply its colour by, and a
    height in metres for bumps.

    :param place: The position, metres.
    :param rock: How much of it is rock, 0 to 1.
    """
    clods = nodes.noise(place, 0.55, 7.0, Roughness=0.62)
    grit = nodes.noise(place, 4.5, 4.0, Roughness=0.7)
    beds = nodes.noise(nodes.vector('MULTIPLY', place, (0.14, 0.14, 0.38)), 1.0, 10.0, Roughness=0.68, Distortion=0.9)
    soil = nodes.math('MULTIPLY', nodes.ramp(clods, 0.25, 0.75, 0.72, 1.25), nodes.ramp(grit, 0.25, 0.75, 0.85, 1.15))
    stone = nodes.math('MULTIPLY', nodes.ramp(beds, 0.3, 0.7, 0.55, 1.45), nodes.ramp(grit, 0.25, 0.75, 0.8, 1.2))
    factor = nodes.math('ADD', nodes.math('MULTIPLY', soil, nodes.math('SUBTRACT', 1.0, rock)),
                        nodes.math('MULTIPLY', stone, rock))
    height = nodes.math('ADD', nodes.math('MULTIPLY', clods, 0.25), nodes.math('MULTIPLY', grit, 0.05))
    return factor, nodes.math('ADD', height, nodes.math('MULTIPLY', nodes.math('MULTIPLY', beds, 1.3), rock))


def seasoned(nodes: Nodes, bare: Any, now: Any) -> Any:
    """The ground's colour in the season it is ``now`` (``seasons.weather``): what grows on it dries in autumn and comes back
    greener than it was; rock and sand do not."""
    channels = nodes.add("ShaderNodeSeparateColor", {"Color": bare}).outputs
    grown = nodes.ramp(nodes.math('SUBTRACT', channels["Green"], nodes.math('MULTIPLY', channels["Red"], 0.72)), 0.0,
                       0.03)
    tinted = nodes.mix(nodes.math('MULTIPLY', now["Dry"], 0.8), bare,
                       nodes.mix(1.0, bare, (2.1, 1.12, 0.95, 1.0), 'MULTIPLY'))
    tinted = nodes.mix(now["Fresh"], tinted, nodes.mix(1.0, bare, (0.95, 1.45, 0.8, 1.0), 'MULTIPLY'))
    return nodes.mix(grown, bare, tinted)


def ground_material(name: str = "Ground", origin: Sequence[float] = (0.0, 0.0)) -> bpy.types.Material:
    """Ground in the colours of the mesh's ``ground_colour``, broken up by finer grain than its
    vertices hold; where it is rock (the colour's alpha) rough and bedded. It turns with the
    season (``seasons``). ``origin``: where its grain has the land's middle, for it to go on from the land beside it."""
    made, nodes, shader = material(name, (0.12, 0.13, 0.06), 0.95)
    place = nodes.place(origin)
    colour = nodes.add("ShaderNodeAttribute", attribute_name=COLOUR)
    factor, height = grain(nodes, place, colour.outputs["Alpha"])
    links = nodes.tree.links
    patches = nodes.noise(place, 0.09, 6.0, Roughness=0.62)
    now = weather(nodes, chance=patches)
    tinted = seasoned(nodes, colour.outputs["Color"], now)
    worn = nodes.vector('SCALE', tinted, scale=factor)
    lying = nodes.math('MULTIPLY', now["Snow"], nodes.ramp(nodes.math('ADD', patches, nodes.math('MULTIPLY', now["Snow"], 0.6)),
                                                           0.45, 0.75))
    _ = links.new(snowed(nodes, worn, lying, low=0.62, high=0.8), shader.inputs["Base Color"])
    _ = links.new(nodes.add("ShaderNodeBump", {"Height": height, "Distance": 1.0, "Strength": 0.7}).outputs[0],
                  shader.inputs["Normal"])
    shader.inputs["Specular IOR Level"].default_value = 0.25
    return made


def mesh(hf: Heightfield, land: Cover, collection: bpy.types.Collection, name: str,
         origin: Sequence[float] = (0.0, 0.0)) -> bpy.types.Object:
    """The land as an object in ``collection``: one vertex to a cell, with ``ground_colour`` and its
    material."""
    obj = to_mesh(hf, name=name, material_masks=False)
    for home in obj.users_collection:
        home.objects.unlink(obj)
    collection.objects.link(obj)
    data = obj.data
    assert isinstance(data, bpy.types.Mesh)
    set_attribute(data, COLOUR, np.concatenate((land.colour, land.layers["ROCK"][..., None]), axis=2).reshape(-1, 4))
    set_attribute(data, WARMTH, land.temperature.ravel())
    data.color_attributes.active_color_name = COLOUR
    data.materials.append(ground_material(name, origin))
    return obj
