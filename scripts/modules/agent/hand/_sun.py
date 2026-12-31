# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What a scene of ``agent.hand`` is lit by, as it is kept in the scene. It needs no other step: the sky and its clouds are painted
from where the sun stands, and what draws a lit picture looks at that sky in turn.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any, cast

import bpy

#: The scene's custom property with its light, as JSON.
KEY = "agent_hand_light"


@dataclass(frozen=True)
class Light:
    """What a scene is lit by. Colours are as displayed (sRGB)."""

    #: Toward the sun, in the world.
    toward: tuple[float, float, float] = (0.4, -0.6, 0.7)
    #: Where the light comes from, if not from where the sun is seen: before a sun that stands low in the picture, a figure's shadow is all legs.
    cast: tuple[float, float, float] | None = None
    sun: tuple[float, float, float] = (1.0, 0.97, 0.91)
    #: How bright the sunlit side is.
    strength: float = 1.0
    #: What is left of a colour in the shade.
    shade: tuple[float, float, float] = (0.66, 0.66, 0.82)
    #: Metres at which the air has taken half of a colour; None for clear air.
    haze: float | None = None
    #: The colour of the air; None for the sky's at the horizon.
    haze_colour: tuple[float, float, float] | None = None
    glow: float = 0.25
    #: How much stronger all colours are in the end, as games grade their pictures.
    vivid: float = 0.0
    #: What share of the land lies in the shadow of clouds, how wide one is in metres, and which of their patterns.
    clouds: float = 0.0
    cloud_size: float = 60.0
    #: How much of the sun a cloud takes from the land under it, 0 to 1.
    cloud_dark: float = 0.8
    cloud_seed: int = 0
    #: Places in the world, each with how far round it, and some with how many times farther along the way the sun shines: there the
    #: clouds let the sun through, or there one stands before it.
    sunlit: tuple[tuple[float, ...], ...] = ()
    shaded: tuple[tuple[float, ...], ...] = ()
    #: How wide the sun is, in degrees: the farther off what casts it stands, the softer the border of a shadow gets. The real one is 0.5.
    soft: float = 1.2
    #: How strongly light streams from a sun in the picture past what stands before it.
    beams: float = 0.0
    #: How bright the edges are that a sun in front of the viewer catches.
    rim: float = 0.0
    #: How wide they are: 1 is a line, 3 a band.
    rim_width: float = 1.0
    #: How much of this shade lies on what has a toon look, which otherwise knows its own alone, 0 to 1. With 1 it is a third deeper too, and
    #: a figure by another third.
    bind: float = 0.0
    #: Which way the brighter side of the sky lies for what stands in the shade, and how much brighter it is; None for the sun's side,
    #: and then for hewn stone only.
    fill: tuple[float, float, float] | None = None
    fill_much: float = 0.0
    #: The colour of a bright part of the sky on that side, as after the sun is down or before it: its light is added in the shade, on what
    #: faces it, and what does not stays dark; None for a sky of one colour.
    fill_colour: tuple[float, float, float] | None = None
    #: Mists that lie in low places, one row each: see ``_mist``.
    mist: tuple[Any, ...] = ()

    @property
    def comes(self) -> tuple[float, float, float]:
        """The way to where the light comes from."""
        return self.toward if self.cast is None else self.cast

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self))


def light_from(kept: str) -> Light:
    """A light as it was written down."""
    given = cast("dict[str, Any]", json.loads(kept))
    return cast(Any, Light)(**{key: tuple(cast("list[Any]", value)) if isinstance(value, list) else value for key, value in given.items()})


def light_of(scene: bpy.types.Scene | None) -> Light:
    """The light a scene is looked at in: as set by hand, else its sun, else as the toon look starts."""
    kept = None if scene is None else scene.get(KEY)
    if isinstance(kept, str):
        try:
            return light_from(kept)
        except (TypeError, ValueError):
            pass
    from .. import toon

    return Light(toward=toon._toon_light_direction())  # pyright: ignore[reportPrivateUsage]
