# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The moods ``agent.lighting`` lights a scene in. One table for the panel, the MCP tool and Python; the panel
reads it as Blender starts, so nothing is loaded here.
"""

from __future__ import annotations

__all__ = ("MOODS", "Light", "Mood", "Setup", "Sky")

from dataclasses import dataclass

Colour = tuple[float, float, float]


@dataclass(frozen=True)
class Light:
    """
    A lamp of a set, placed by where it stands from the subject.

    :ivar turn: Degrees about it from the camera, counterclockwise from above.
    :ivar height: Degrees up from level.
    :ivar far: How many times the subject's radius away.
    :ivar size: How large, in the subject's radii: a large one is soft. One number, or width and height.
    :ivar level: How much light it gives the subject; a main light has about 1.
    """

    name: str
    turn: float
    height: float
    far: float
    size: float | tuple[float, float]
    level: float
    colour: Colour = (1.0, 1.0, 1.0)
    #: Whether it throws shadows; what only lifts the darkness does not.
    shadow: bool = True


@dataclass(frozen=True)
class Sky:
    """
    :ivar height: The sun's height in degrees; under -8 it is night, and the moon's is ``moon``.
    :ivar turn: Degrees from the camera to where the light comes from: 0 is from behind it, 180 against it.
    :ivar strength: How strong the sun or moon is, and ``fill`` the light of the sky, 1 being as in nature.
    """

    height: float
    turn: float = 60.0
    clouds: float = 0.2
    strength: float = 1.0
    fill: float = 1.0
    moon: float = 38.0


@dataclass(frozen=True)
class Setup:
    """
    How a mood is made in one kind of place.

    :ivar sky: The sky, or None for darkness of the colour ``around``.
    :ivar around: What light comes from everywhere, and ``back`` what is seen behind it all; for no sky.
    :ivar lamps: How brightly the lamps that are in the scene burn, and ``flames`` its candles and fires.
    :ivar haze: How thick the air is, 0 to 1.
    :ivar bright: How bright the picture is to be: 0.18 is usual.
    :ivar warmth: How warm its colours are, -1 to 1.
    """

    sky: Sky | None = None
    lights: tuple[Light, ...] = ()
    around: Colour = (0.0, 0.0, 0.0)
    back: Colour = (0.0, 0.0, 0.0)
    lamps: float = 0.0
    flames: float = 1.0
    haze: float = 0.0
    bright: float = 0.18
    warmth: float = 0.0
    contrast: str = "AgX - Medium High Contrast"
    backdrop: Colour | None = None


@dataclass(frozen=True)
class Mood:
    label: str
    note: str
    icon: str
    outside: Setup
    #: In a room; None is as outside.
    indoors: Setup | None = None


_WARM, _COOL = (1.0, 0.86, 0.68), (0.66, 0.8, 1.0)
_NIGHT = Sky(-16.0)

#: Every mood, by name.
MOODS: dict[str, Mood] = {
    "GOLDEN_HOUR": Mood("Golden Hour", "A low, warm sun from the side, with long shadows", 'LIGHT_SUN',
                        Setup(Sky(9.0, 62.0, 0.25, 1.35, 0.8), bright=0.36, warmth=0.45,
                              contrast="AgX - Medium High Contrast"),
                        Setup(Sky(11.0, 100.0, 0.2, 1.9), lamps=0.3, bright=0.17, warmth=0.15)),
    "BRIGHT_DAY": Mood("Bright Day", "A high sun and a blue sky", 'SHADING_RENDERED',
                       Setup(Sky(48.0, 45.0, 0.15), bright=0.26, warmth=0.12, contrast="AgX - Punchy"),
                       Setup(Sky(34.0, 80.0, 0.15, 1.2), bright=0.26, contrast="AgX - Base Contrast")),
    "OVERCAST": Mood("Overcast", "Soft, even light with hardly a shadow", 'MATFLUID',
                     Setup(Sky(40.0, 45.0, 1.0), bright=0.18, contrast="AgX - Base Contrast"),
                     Setup(Sky(40.0, 80.0, 1.0), lamps=0.25, bright=0.18, contrast="AgX - Base Contrast")),
    "MISTY": Mood("Misty Morning", "A pale sun through mist", 'MOD_FLUIDSIM',
                  Setup(Sky(14.0, 120.0, 0.7), haze=0.5, bright=0.2, warmth=0.1),
                  Setup(Sky(20.0, 110.0, 0.4, 1.2, 1.4), haze=0.1, bright=0.2, contrast="AgX - Base Contrast")),
    "BLUE_HOUR": Mood("Blue Hour", "Just after sunset: a deep blue sky, and the lamps on", 'NODE_COMPOSITING',
                      Setup(Sky(-5.0, 150.0, 0.2), lamps=1.0, bright=0.11, warmth=-0.12),
                      Setup(Sky(-5.0, 100.0, 0.2, 1.0, 2.5), lamps=0.55, bright=0.12, warmth=-0.18)),
    "MOONLIGHT": Mood("Moonlight", "Night with a cold moon, the lamps out", 'LIGHT_HEMI',
                      Setup(Sky(-18.0, 72.0, 0.15, 1.0, 1.6), flames=0.6, bright=0.08),
                      Setup(Sky(-18.0, 100.0, 0.1, 0.5, 0.25, 30.0), (Light("Night", 0.0, 89.0, 9.0, 2.4, 0.014,
                                                                            (0.4, 0.6, 1.0), False),), flames=0.0,
                            bright=0.06)),
    "COZY": Mood("Cozy Evening", "Warm lamps and firelight, dark outside", 'LIGHT_POINT',
                 Setup(None, (Light("Fire", 48.0, 14.0, 2.6, 0.7, 1.0, (1.0, 0.5, 0.2)),
                              Light("Glow", -110.0, 22.0, 3.0, 1.2, 0.4, (1.0, 0.42, 0.16))),
                       (0.02, 0.022, 0.036), (0.006, 0.007, 0.014), lamps=1.0, bright=0.15),
                 Setup(_NIGHT, lamps=0.8, flames=1.6, bright=0.11)),
    "DRAMATIC": Mood("Dramatic", "One hard light from the side, the rest in shadow", 'LIGHT_SPOT',
                     Setup(None, (Light("Key", 78.0, 38.0, 4.0, 0.5, 2.0, (1.0, 0.92, 0.82)),
                                  Light("Edge", -150.0, 25.0, 3.5, 1.0, 0.3, _COOL)),
                           (0.012, 0.013, 0.016), (0.004, 0.0045, 0.006), haze=0.1, bright=0.16),
                     Setup(Sky(26.0, 110.0, 0.0, 2.2), flames=0.4, bright=0.09)),
    "HORROR": Mood("Horror", "Sickly light from below, a cold edge, and thick air", 'GHOST_ENABLED',
                   Setup(None, (Light("From Below", 18.0, -32.0, 2.4, 0.35, 1.0, (0.62, 0.85, 0.42)),
                                Light("Edge", 150.0, 30.0, 3.5, 0.9, 1.3, (0.34, 0.52, 0.85))),
                         (0.004, 0.0065, 0.008), (0.001, 0.0018, 0.0024), flames=0.5, haze=0.35, bright=0.1,
                         contrast="AgX - High Contrast"),
                   Setup(Sky(-18.0, 120.0, 0.3, 0.8, 0.25, 26.0),
                         (Light("From Below", 25.0, -40.0, 0.5, 0.15, 0.05, (0.62, 0.85, 0.36)),
                          Light("Night", 0.0, 89.0, 9.0, 2.4, 0.01, (0.42, 0.7, 0.62), False)), flames=0.05, haze=0.08,
                         bright=0.045, contrast="AgX - High Contrast")),
    "NEON": Mood("Neon", "Magenta from one side and blue from the other", 'SHADERFX',
                 Setup(None, (Light("Magenta", 72.0, 14.0, 3.0, 1.4, 1.0, (1.0, 0.06, 0.5)),
                              Light("Blue", -72.0, 14.0, 3.0, 1.4, 1.0, (0.04, 0.42, 1.0)),
                              Light("Violet", 178.0, 45.0, 3.0, 1.0, 0.6, (0.42, 0.08, 1.0))),
                       (0.01, 0.006, 0.02), (0.006, 0.004, 0.014), lamps=0.15, bright=0.16, contrast="AgX - Punchy"),
                 Setup(_NIGHT, (Light("Magenta", 80.0, 30.0, 3.0, 0.8, 1.0, (1.0, 0.06, 0.5)),
                                Light("Blue", -80.0, 30.0, 3.0, 0.8, 1.0, (0.04, 0.42, 1.0))),
                       lamps=0.06, flames=0.4, bright=0.09, contrast="AgX - Punchy")),
    "PRODUCT": Mood("Product Shot", "Large soft lights and a plain backdrop, as in a studio", 'SHADING_TEXTURE',
                    Setup(None, (Light("Key", -42.0, 42.0, 3.2, 2.2, 0.9), Light("Fill", 58.0, 18.0, 3.6, 2.6, 0.3),
                                 Light("Edge", 158.0, 38.0, 3.2, (0.5, 2.4), 1.2),
                                 Light("Top", 0.0, 86.0, 3.4, 2.4, 0.35)),
                          (0.16, 0.165, 0.17), (0.5, 0.5, 0.5), bright=0.3, contrast="AgX - Base Contrast",
                          backdrop=(0.62, 0.62, 0.61)),
                    Setup(Sky(36.0, 80.0, 0.5), (Light("Soft Light", 0.0, 89.0, 9.0, 2.4, 1.0, (1.0, 0.97, 0.93)),),
                          lamps=0.35, bright=0.28, contrast="AgX - Base Contrast")),
    "PORTRAIT": Mood("Portrait", "A main light, a soft fill and an edge from behind", 'OUTLINER_OB_ARMATURE',
                     Setup(None, (Light("Key", 40.0, 36.0, 3.0, 1.3, 1.0, _WARM),
                                  Light("Fill", -52.0, 10.0, 4.0, 2.6, 0.2, _COOL),
                                  Light("Edge", -162.0, 38.0, 3.0, 0.8, 1.5, (1.0, 0.95, 0.88))),
                           (0.03, 0.032, 0.036), (0.045, 0.047, 0.052), lamps=0.4, bright=0.2)),
}
