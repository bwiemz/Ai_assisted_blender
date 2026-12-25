# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""What a weather is made of (``SETTINGS``) and the weathers there are (``KINDS``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = (
    "KINDS",
    "SETTINGS",
    "Kind",
    "Setting",
    "values_of",
)


@dataclass(frozen=True)
class Setting:
    """One number of the weather: a custom property of the ``Weather`` object."""

    label: str
    note: str
    high: float = 1.0
    #: The heading it stands under in the panel.
    part: str = "Sky"


SETTINGS: dict[str, Setting] = {
    "rain": Setting("Rain", "How hard it rains", part="Falling"),
    "snowfall": Setting("Falling Snow", "How thickly it snows", part="Falling"),
    "wind": Setting("Wind", "How fast the wind blows, in metres a second: 5 is a breeze, 20 a gale", 40.0, "Falling"),
    "wind_from": Setting("Wind From", "Where the wind comes from, in degrees clockwise from north (Y): 90 is an east "
                         "wind", 360.0, "Falling"),
    "wet": Setting("Wet", "How wet everything under the open sky is", part="Ground"),
    "puddles": Setting("Puddles", "How much of the level ground is under water", part="Ground"),
    "settled_snow": Setting("Settled Snow", "How much snow lies on what is under the open sky", part="Ground"),
    "clouds": Setting("Clouds", "How much of the sky, and of the sun, is behind clouds"),
    "darkness": Setting("Darkness", "How dark the clouds are"),
    "fog": Setting("Fog", "How thick the fog is"),
    "lightning": Setting("Lightning", "How often lightning strikes: at 1 about every two seconds"),
}


@dataclass(frozen=True)
class Kind:
    """A weather: each of its settings at strength 0 and at strength 1; the rest are 0."""

    label: str
    note: str
    icon: str
    parts: Mapping[str, tuple[float, float]]


KINDS: dict[str, Kind] = {
    "CLEAR": Kind("Clear", "Dry, with no more clouds than the sky has of its own", 'LIGHT_SUN', {}),
    "OVERCAST": Kind("Overcast", "Clouds from one horizon to the other", 'OUTLINER_OB_VOLUME', {
        "clouds": (0.55, 1.0), "darkness": (0.0, 0.4), "wind": (2.0, 5.0)}),
    "RAIN": Kind("Rain", "From a drizzle to a downpour, on ground that shines and fills with puddles", 'MOD_FLUIDSIM', {
        "rain": (0.08, 1.0), "wet": (0.55, 1.0), "puddles": (0.0, 0.7), "clouds": (0.85, 1.0),
        "darkness": (0.15, 0.55), "fog": (0.03, 0.16), "wind": (1.0, 6.0)}),
    "STORM": Kind("Thunderstorm", "Driving rain under black clouds, with lightning", 'FORCE_TURBULENCE', {
        "rain": (0.35, 1.0), "wet": (0.8, 1.0), "puddles": (0.25, 0.8), "clouds": (0.95, 1.0),
        "darkness": (0.6, 1.0), "fog": (0.05, 0.18), "wind": (7.0, 18.0), "lightning": (0.2, 1.0)}),
    "SNOW": Kind("Snow", "Flakes coming down on ground that turns white", 'FREEZE', {
        "snowfall": (0.12, 1.0), "settled_snow": (0.25, 0.95), "clouds": (0.8, 1.0), "darkness": (0.0, 0.2),
        "fog": (0.04, 0.2), "wind": (0.3, 2.5)}),
    "BLIZZARD": Kind("Blizzard", "Snow driven almost level, and little to be seen through it", 'FORCE_WIND', {
        "snowfall": (0.6, 1.0), "settled_snow": (0.6, 1.0), "clouds": (1.0, 1.0), "darkness": (0.1, 0.4),
        "fog": (0.3, 0.75), "wind": (9.0, 22.0)}),
    "FOG": Kind("Fog", "What is far off fades out; at full strength so does what is near", 'ALIGN_JUSTIFY', {
        "fog": (0.12, 1.0), "clouds": (0.4, 0.9), "darkness": (0.0, 0.1), "wet": (0.1, 0.4), "wind": (0.3, 0.3)}),
    "AFTER_RAIN": Kind("After the Rain", "The clouds break and the wet ground shines", 'LIGHT_HEMI', {
        "wet": (0.6, 1.0), "puddles": (0.3, 0.8), "clouds": (0.35, 0.6), "fog": (0.0, 0.06), "wind": (1.0, 3.0)}),
}


def values_of(kind: str, strength: float) -> dict[str, float]:
    """Every setting but where the wind comes from, for a weather at a strength from 0 to 1."""
    parts = KINDS[kind].parts
    return {key: parts[key][0] + (parts[key][1] - parts[key][0]) * strength if key in parts else 0.0
            for key in SETTINGS if key != "wind_from"}
