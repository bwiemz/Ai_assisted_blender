# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Fabric presets for draping: stiffness along and across the grain, bending, weight, thickness,
friction and shrinkage.

The values are approximate, chosen so the presets drape differently in a plausible order
(chiffon and silk flow, denim and leather hold their shape); they are not measured from real
cloth. Stiffness is in physical units and becomes solver compliance per edge in ``drape``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ("FABRICS", "Fabric")


@dataclass(frozen=True)
class Fabric:
    """
    How a fabric behaves.

    :param stretch_warp: Resistance to stretching along the warp (the grain), N/m.
    :param stretch_weft: The same across the grain (the weft), N/m.
    :param shear: Resistance to shearing (pulling on the bias), N/m.
    :param bend: Bending stiffness, N·m. Lower drapes in finer folds.
    :param density: Weight, kg/m².
    :param thickness: Distance kept from colliders and from lower layers, m.
    :param friction: Coulomb friction against colliders.
    :param shrink_warp: Share by which rest lengths shrink along the warp: 0.05 makes the cloth
        want to be 5% shorter there, so it pulls tight (elastic waistbands, fitted knits).
    :param shrink_weft: The same across the grain.
    :param damping: Velocity lost per second, as a share.
    """

    stretch_warp: float
    stretch_weft: float
    shear: float
    bend: float
    density: float
    thickness: float
    friction: float
    shrink_warp: float = 0.0
    shrink_weft: float = 0.0
    damping: float = 0.5


#: Named presets for ``Panel.fabric``.
FABRICS: dict[str, Fabric] = {
    "cotton": Fabric(2000.0, 1500.0, 300.0, 5e-6, 0.15, 0.002, 0.4),
    "denim": Fabric(6000.0, 4000.0, 800.0, 4e-5, 0.40, 0.003, 0.5),
    "silk": Fabric(1200.0, 1000.0, 150.0, 5e-7, 0.07, 0.0015, 0.2),
    "chiffon": Fabric(400.0, 300.0, 50.0, 1e-7, 0.04, 0.0015, 0.25),
    "leather": Fabric(8000.0, 8000.0, 3000.0, 2e-4, 0.80, 0.003, 0.6),
    "wool": Fabric(1000.0, 800.0, 200.0, 2e-5, 0.30, 0.003, 0.5),
    "knit": Fabric(150.0, 80.0, 60.0, 5e-6, 0.20, 0.002, 0.45),
}
