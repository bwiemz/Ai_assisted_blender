# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Facade styles: rule sets for ``building.grammar``, each a dict of ``start`` (the rule a facade
starts as), ``rules``, ``floor_height`` (metres) and ``floor_rules`` (the rules that make one
floor each, counted as floors).

- ``VICTORIAN``: a rusticated ground floor of shop fronts or doors under a cornice; upper floors
  of round-arched windows with keystones, a bay window every third bay, a cornice per floor;
  floors 3.6 m.
- ``MODERN``: a glazed ground floor under a sign band; upper floors of curtain wall, mullions
  every 1.5 m above a spandrel; a parapet with a coping; floors 3.4 m.

A custom style is a dict of the same keys.
"""

from __future__ import annotations

__all__ = ("STYLES",)

from typing import Any

_RUSTIC: dict[str, Any] = {"rusticated": True}

_VICTORIAN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.6,
    "floor_rules": ["ground", "upper_floor"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "3.6m", "rule": "ground"}, {"size": "~3.6m", "rule": "upper_floor"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.35m", "rule": "CORNICE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3m", "rule": "ground_bay"}]},
        "ground_bay": {"choose": [{"rule": "shop_bay", "weight": 2.0}, {"rule": "door_bay", "weight": 1.0}]},
        "shop_bay": {"split": "X", "parts": [
            {"size": "0.3m", "rule": "WALL", "args": _RUSTIC},
            {"size": "1r", "rule": "SHOPFRONT"},
            {"size": "0.3m", "rule": "WALL", "args": _RUSTIC}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL", "args": _RUSTIC},
            {"size": "1.2m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL", "args": _RUSTIC}]},
        "door_column": {"split": "Y", "parts": [
            {"size": "2.6m", "rule": "DOOR"},
            {"size": "1r", "rule": "WALL", "args": _RUSTIC}]},
        "upper_floor": {"split": "Y", "parts": [{"size": "1r", "rule": "upper_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "upper_bays": {"split": "X", "parts": [{"size": "~3m", "rule": ["window_bay", "window_bay", "oriel_bay"]}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "1.3m", "rule": "arch_column"},
            {"size": "1r", "rule": "WALL"}]},
        "arch_column": {"split": "Y", "parts": [
            {"size": "0.8m", "rule": "WALL"},
            {"size": "2.2m", "rule": "ARCH_WINDOW", "args": {"keystone": True}},
            {"size": "1r", "rule": "WALL"}]},
        "oriel_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "2.0m", "rule": "oriel_column"},
            {"size": "1r", "rule": "WALL"}]},
        "oriel_column": {"split": "Y", "parts": [
            {"size": "0.5m", "rule": "WALL"},
            {"size": "2.6m", "rule": "BAY_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

_MODERN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.4,
    "floor_rules": ["ground", "upper_floor"],
    "rules": {
        "facade": {"split": "Y", "parts": [
            {"size": "3.4m", "rule": "ground"},
            {"size": "~3.4m", "rule": "upper_floor"},
            {"size": "1.0m", "rule": "parapet"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_glass"}, {"size": "0.8m", "rule": "SIGN"}]},
        "ground_glass": {"split": "X", "parts": [
            {"size": "0.4m", "rule": "PILLAR"},
            {"size": "1r", "rule": "SHOPFRONT", "args": {"riser": 0.2}},
            {"size": "0.4m", "rule": "PILLAR"}]},
        "upper_floor": {"split": "Y", "parts": [
            {"size": "0.6m", "rule": "WALL"},
            {"size": "1r", "rule": "CURTAIN_WALL", "args": {"mullion": 1.5}}]},
        "parapet": {"split": "Y", "parts": [{"size": "1r", "rule": "WALL"}, {"size": "0.15m", "rule": "CORNICE"}]},
    },
}

#: The built-in facade styles, by name.
STYLES: dict[str, dict[str, Any]] = {"VICTORIAN": _VICTORIAN, "MODERN": _MODERN}
