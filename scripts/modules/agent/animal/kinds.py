# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
How the kinds of four-legged animals are built: where their joints lie standing square, seen from the
side, and how thick they are there. Heights are shares of the height at the withers (the top of the
shoulders); ``ahead`` is how far in front of the front feet a place is.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ("KINDS", "Kind")

#: (ahead, up), or with how far to the side it is between them: (ahead, side, up).
Flat = tuple[float, float]
Place = tuple[float, float, float]


@dataclass(frozen=True)
class Kind:
    """
    A kind of animal, in heights at the withers.

    :ivar height: The height at the withers, metres.
    :ivar front: The front leg's joints: the shoulder blade's top, the shoulder, elbow, carpus (the
        "knee"), the ball the toes bend at (a hoofed animal's fetlock), the toe's tip.
    :ivar hind: The hind leg's: hip, stifle (the knee), hock, ball, toe's tip.
    :ivar trunk: Along the trunk from the rump forward: ahead, the back's height, the belly's, half its width.
    :ivar neck: The neck's middle from its base to the back of the head, each with its half thickness.
    :ivar head: From the back of the head to the nose, each with its half thickness.
    :ivar tail: From its root to its tip, each with its half thickness.
    :ivar ear: The ear's root and tip.
    :ivar eye: Where an eye is.
    :ivar front_thick, hind_thick: Half the leg's thickness at each joint of ``front`` and ``hind``.
    :ivar hoofed: It walks on hooves: its ball is off the ground.
    :ivar coat, belly, points: Its colours: back, belly, and feet and nose, linear.
    :ivar supple: How far its back bends in a gallop, degrees each way.
    """

    height: float
    front: tuple[Place, Place, Place, Place, Place, Place]
    hind: tuple[Place, Place, Place, Place, Place]
    trunk: tuple[tuple[float, float, float, float], ...]
    neck: tuple[Place, ...]
    head: tuple[Place, ...]
    tail: tuple[Place, ...]
    ear: tuple[Place, Place]
    eye: Place
    front_thick: tuple[float, float, float, float, float, float]
    hind_thick: tuple[float, float, float, float, float]
    hoofed: bool = False
    coat: tuple[float, float, float] = (0.3, 0.17, 0.08)
    belly: tuple[float, float, float] = (0.5, 0.36, 0.22)
    points: tuple[float, float, float] = (0.03, 0.025, 0.02)
    supple: float = 10.0


KINDS: Mapping[str, Kind] = {
    "DOG": Kind(
        0.6,
        front=((-0.07, 0.05, 0.96), (0.08, 0.105, 0.67), (-0.05, 0.12, 0.5), (-0.025, 0.115, 0.17), (0.0, 0.115, 0.04),
               (0.085, 0.115, 0.012)),
        hind=((-0.93, 0.09, 0.79), (-0.83, 0.115, 0.5), (-1.07, 0.105, 0.25), (-0.985, 0.105, 0.04), (-0.9, 0.105, 0.012)),
        trunk=((-1.07, 0.88, 0.74, 0.07), (-0.92, 0.95, 0.62, 0.125), (-0.7, 0.94, 0.61, 0.12), (-0.45, 0.945, 0.55, 0.135),
               (-0.2, 0.96, 0.46, 0.145), (0.0, 0.97, 0.47, 0.13), (0.13, 0.9, 0.58, 0.09)),
        neck=((0.03, 0.8, 0.15), (0.13, 0.95, 0.12), (0.22, 1.1, 0.105)),
        head=((0.24, 1.15, 0.115), (0.35, 1.17, 0.095), (0.43, 1.11, 0.06), (0.56, 1.085, 0.045)),
        tail=((-1.08, 0.87, 0.045), (-1.22, 0.8, 0.045), (-1.34, 0.68, 0.045), (-1.42, 0.55, 0.035), (-1.46, 0.44, 0.015)),
        ear=((0.24, 0.07, 1.24), (0.21, 0.095, 1.37)), eye=(0.395, 0.062, 1.185),
        front_thick=(0.05, 0.09, 0.062, 0.036, 0.036, 0.02), hind_thick=(0.12, 0.085, 0.036, 0.034, 0.02),
        coat=(0.26, 0.13, 0.05), belly=(0.5, 0.33, 0.17), supple=16.0),
    "CAT": Kind(
        0.27,
        front=((-0.08, 0.05, 0.96), (0.06, 0.105, 0.66), (-0.08, 0.115, 0.49), (-0.03, 0.11, 0.17), (0.0, 0.11, 0.045),
               (0.095, 0.11, 0.015)),
        hind=((-1.13, 0.09, 0.8), (-0.97, 0.115, 0.52), (-1.27, 0.105, 0.24), (-1.16, 0.105, 0.045), (-1.05, 0.105, 0.015)),
        trunk=((-1.28, 0.88, 0.7, 0.08), (-1.12, 0.98, 0.58, 0.125), (-0.85, 0.96, 0.52, 0.135), (-0.5, 0.94, 0.48, 0.14),
               (-0.2, 0.96, 0.47, 0.135), (0.0, 0.96, 0.52, 0.12), (0.1, 0.9, 0.6, 0.08)),
        neck=((0.03, 0.8, 0.14), (0.1, 0.92, 0.115), (0.16, 1.03, 0.105)),
        head=((0.18, 1.08, 0.13), (0.28, 1.1, 0.125), (0.36, 1.06, 0.08), (0.42, 1.045, 0.05)),
        tail=((-1.3, 0.87, 0.04), (-1.5, 0.76, 0.04), (-1.68, 0.6, 0.038), (-1.86, 0.5, 0.036), (-2.04, 0.52, 0.03)),
        ear=((0.21, 0.085, 1.19), (0.2, 0.115, 1.34)), eye=(0.365, 0.062, 1.115),
        front_thick=(0.05, 0.08, 0.055, 0.038, 0.042, 0.026), hind_thick=(0.12, 0.09, 0.036, 0.04, 0.026),
        coat=(0.22, 0.15, 0.09), belly=(0.55, 0.47, 0.38), points=(0.12, 0.05, 0.045), supple=20.0),
    "HORSE": Kind(
        1.6,
        front=((-0.09, 0.05, 0.97), (0.13, 0.1, 0.66), (-0.02, 0.105, 0.55), (0.0, 0.095, 0.31), (-0.012, 0.095, 0.115),
               (0.055, 0.095, 0.008)),
        hind=((-0.9, 0.085, 0.79), (-0.76, 0.115, 0.56), (-1.03, 0.095, 0.36), (-0.99, 0.095, 0.115), (-0.92, 0.095, 0.008)),
        trunk=((-1.05, 0.9, 0.72, 0.08), (-0.9, 0.98, 0.58, 0.155), (-0.65, 0.95, 0.53, 0.165), (-0.35, 0.93, 0.47, 0.17),
               (-0.1, 0.99, 0.46, 0.15), (0.05, 0.97, 0.5, 0.13), (0.17, 0.86, 0.6, 0.09)),
        neck=((0.05, 0.82, 0.17), (0.2, 0.98, 0.13), (0.34, 1.16, 0.1), (0.42, 1.27, 0.08)),
        head=((0.45, 1.3, 0.085), (0.56, 1.21, 0.085), (0.67, 1.06, 0.055), (0.73, 0.98, 0.05)),
        tail=((-1.06, 0.9, 0.035), (-1.14, 0.8, 0.05), (-1.16, 0.65, 0.055), (-1.16, 0.5, 0.05), (-1.15, 0.36, 0.02)),
        ear=((0.42, 0.035, 1.36), (0.44, 0.05, 1.46)), eye=(0.55, 0.066, 1.255),
        front_thick=(0.05, 0.1, 0.07, 0.04, 0.03, 0.035), hind_thick=(0.15, 0.1, 0.048, 0.03, 0.035), hoofed=True,
        coat=(0.17, 0.065, 0.025), belly=(0.24, 0.11, 0.05), supple=5.0),
    "COW": Kind(
        1.4,
        front=((-0.08, 0.06, 0.95), (0.11, 0.13, 0.62), (-0.04, 0.13, 0.5), (0.0, 0.11, 0.27), (-0.01, 0.11, 0.095),
               (0.06, 0.11, 0.008)),
        hind=((-1.02, 0.11, 0.79), (-0.87, 0.15, 0.53), (-1.14, 0.12, 0.34), (-1.09, 0.12, 0.095), (-1.02, 0.12, 0.008)),
        trunk=((-1.2, 0.94, 0.72, 0.1), (-1.05, 1.0, 0.52, 0.185), (-0.75, 0.98, 0.41, 0.21), (-0.4, 0.96, 0.37, 0.22),
               (-0.1, 0.99, 0.38, 0.19), (0.05, 0.98, 0.4, 0.15), (0.17, 0.88, 0.5, 0.1)),
        neck=((0.07, 0.8, 0.18), (0.21, 0.92, 0.14), (0.32, 1.0, 0.115)),
        head=((0.36, 1.06, 0.11), (0.46, 1.0, 0.1), (0.57, 0.87, 0.075), (0.62, 0.8, 0.068)),
        tail=((-1.21, 0.95, 0.03), (-1.26, 0.8, 0.022), (-1.27, 0.62, 0.02), (-1.27, 0.45, 0.024), (-1.27, 0.32, 0.02)),
        ear=((0.36, 0.1, 1.09), (0.33, 0.21, 1.07)), eye=(0.46, 0.085, 1.045),
        front_thick=(0.06, 0.12, 0.085, 0.048, 0.036, 0.042), hind_thick=(0.17, 0.12, 0.052, 0.036, 0.042), hoofed=True,
        coat=(0.05, 0.035, 0.028), belly=(0.65, 0.6, 0.53), supple=4.0),
    "DEER": Kind(
        1.0,
        front=((-0.08, 0.04, 0.96), (0.09, 0.085, 0.69), (-0.02, 0.09, 0.59), (0.0, 0.08, 0.33), (-0.012, 0.08, 0.11),
               (0.05, 0.08, 0.008)),
        hind=((-0.8, 0.075, 0.83), (-0.67, 0.095, 0.61), (-0.93, 0.08, 0.41), (-0.87, 0.08, 0.11), (-0.81, 0.08, 0.008)),
        trunk=((-0.94, 0.94, 0.78, 0.06), (-0.8, 1.02, 0.66, 0.11), (-0.55, 0.98, 0.61, 0.12), (-0.28, 0.96, 0.56, 0.125),
               (-0.05, 0.98, 0.56, 0.11), (0.05, 0.95, 0.6, 0.095), (0.12, 0.87, 0.67, 0.07)),
        neck=((0.04, 0.85, 0.11), (0.14, 1.02, 0.08), (0.22, 1.19, 0.065), (0.27, 1.32, 0.06)),
        head=((0.3, 1.37, 0.07), (0.38, 1.34, 0.062), (0.47, 1.26, 0.04), (0.54, 1.21, 0.032)),
        tail=((-0.95, 0.95, 0.03), (-1.0, 0.91, 0.035), (-1.03, 0.86, 0.03), (-1.05, 0.81, 0.02)),
        ear=((0.28, 0.055, 1.42), (0.23, 0.15, 1.52)), eye=(0.385, 0.05, 1.37),
        front_thick=(0.04, 0.075, 0.05, 0.027, 0.022, 0.024), hind_thick=(0.115, 0.075, 0.032, 0.022, 0.024), hoofed=True,
        coat=(0.24, 0.11, 0.045), belly=(0.55, 0.42, 0.3), supple=12.0),
    "BEAR": Kind(
        1.0,
        front=((-0.08, 0.07, 0.95), (0.09, 0.16, 0.62), (-0.06, 0.18, 0.45), (-0.05, 0.17, 0.13), (0.01, 0.17, 0.045),
               (0.13, 0.17, 0.02)),
        hind=((-0.96, 0.13, 0.7), (-0.83, 0.18, 0.42), (-1.05, 0.16, 0.13), (-0.93, 0.16, 0.045), (-0.8, 0.16, 0.02)),
        trunk=((-1.16, 0.8, 0.55, 0.12), (-1.0, 0.92, 0.42, 0.22), (-0.7, 0.93, 0.37, 0.25), (-0.35, 0.94, 0.36, 0.25),
               (-0.08, 1.0, 0.38, 0.22), (0.08, 0.95, 0.44, 0.17), (0.18, 0.86, 0.55, 0.12)),
        neck=((0.08, 0.76, 0.2), (0.2, 0.82, 0.17), (0.3, 0.87, 0.15)),
        head=((0.34, 0.9, 0.15), (0.45, 0.9, 0.125), (0.56, 0.82, 0.075), (0.65, 0.79, 0.055)),
        tail=((-1.17, 0.77, 0.05), (-1.22, 0.72, 0.04), (-1.25, 0.67, 0.025)),
        ear=((0.35, 0.115, 1.03), (0.34, 0.14, 1.1)), eye=(0.52, 0.07, 0.93),
        front_thick=(0.08, 0.15, 0.105, 0.075, 0.07, 0.035), hind_thick=(0.2, 0.14, 0.08, 0.07, 0.035),
        coat=(0.09, 0.04, 0.018), belly=(0.13, 0.065, 0.03), supple=12.0),
}
