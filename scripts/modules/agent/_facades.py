# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The rules of the facade styles there are from the start: ``agent.building.styles`` says what each
looks like and what the keys mean. Data alone, for whoever only needs their names.
"""

from __future__ import annotations

__all__ = ("STYLES",)

from typing import Any

_RUSTIC: dict[str, Any] = {"rusticated": True}

_VICTORIAN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.6,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "QUOINS",
    "roofs": ["MANSARD", "HIP", "GABLE"],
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
    "corner": "PILLAR",
    "roofs": ["FLAT"],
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

_EAST_ASIAN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.3,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["HIP", "GABLE"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "3.3m", "rule": "ground"}, {"size": "~3.3m", "rule": "upper_floor"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.6m", "rule": "EAVE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3m", "rule": ["door_bay", "lattice_bay"]},
                                                {"size": "0.25m", "rule": "POST"}]},
        "lattice_bay": {"split": "X", "parts": [
            {"size": "0.25m", "rule": "POST"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.6m", "rule": "ground_window"},
            {"size": "1r", "rule": "WALL"}]},
        "ground_window": {"split": "Y", "parts": [
            {"size": "0.7m", "rule": "WALL"},
            {"size": "1.6m", "rule": "LATTICE_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "0.25m", "rule": "POST"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.4m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "2.5m", "rule": "DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "Y", "parts": [{"size": "1r", "rule": "upper_bays"}, {"size": "0.6m", "rule": "EAVE"}]},
        "upper_bays": {"split": "X", "parts": [{"size": "~3m", "rule": "window_bay"}, {"size": "0.25m", "rule": "POST"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "0.25m", "rule": "POST"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.6m", "rule": "upper_window"},
            {"size": "1r", "rule": "WALL"}]},
        "upper_window": {"split": "Y", "parts": [
            {"size": "0.8m", "rule": "WALL"},
            {"size": "1.3m", "rule": "LATTICE_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

_GOTHIC: dict[str, Any] = {
    "start": "facade",
    "floor_height": 4.0,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "QUOINS",
    "roofs": ["GABLE", "HIP"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "4.0m", "rule": "ground"}, {"size": "~4.0m", "rule": "upper_floor"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3.2m", "rule": ["door_bay", "window_bay", "window_bay"]},
                                                {"size": "0.5m", "rule": "BUTTRESS"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "BUTTRESS"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.4m", "rule": "ground_window"},
            {"size": "1r", "rule": "WALL"}]},
        "ground_window": {"split": "Y", "parts": [
            {"size": "0.9m", "rule": "WALL"},
            {"size": "2.4m", "rule": "TRACERY_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "BUTTRESS"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.8m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "3.4m", "rule": "POINTED_DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "Y", "parts": [{"size": "1r", "rule": "upper_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "upper_bays": {"split": "X", "parts": [{"size": "~3.2m", "rule": "upper_bay"},
                                               {"size": "0.5m", "rule": "BUTTRESS"}]},
        "upper_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "BUTTRESS"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.4m", "rule": "upper_window"},
            {"size": "1r", "rule": "WALL"}]},
        "upper_window": {"split": "Y", "parts": [
            {"size": "0.6m", "rule": "WALL"},
            {"size": "2.4m", "rule": "TRACERY_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

_INDUSTRIAL: dict[str, Any] = {
    "start": "facade",
    "floor_height": 4.0,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["FLAT"],
    "rules": {
        "facade": {"split": "Y", "parts": [
            {"size": "4.0m", "rule": "ground"},
            {"size": "~4.0m", "rule": "upper_floor"},
            {"size": "0.8m", "rule": "parapet"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3.6m", "rule": ["door_bay", "window_bay"]},
                                                {"size": "0.5m", "rule": "PIER"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "PIER"},
            {"size": "1r", "rule": "WALL"},
            {"size": "2.4m", "rule": "ground_window"},
            {"size": "1r", "rule": "WALL"}]},
        "ground_window": {"split": "Y", "parts": [
            {"size": "1.0m", "rule": "WALL"},
            {"size": "2.2m", "rule": "STEEL_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "PIER"},
            {"size": "0.2m", "rule": "WALL"},
            {"size": "1r", "rule": "door_column"},
            {"size": "0.2m", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "3.3m", "rule": "ROLLER_DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "X", "parts": [{"size": "~3.6m", "rule": "upper_bay"}, {"size": "0.5m", "rule": "PIER"}]},
        "upper_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "PIER"},
            {"size": "1r", "rule": "WALL"},
            {"size": "2.4m", "rule": "upper_window"},
            {"size": "1r", "rule": "WALL"}]},
        "upper_window": {"split": "Y", "parts": [
            {"size": "0.9m", "rule": "WALL"},
            {"size": "2.4m", "rule": "STEEL_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "parapet": {"split": "Y", "parts": [{"size": "1r", "rule": "WALL"}, {"size": "0.15m", "rule": "CORNICE"}]},
    },
}

_COTTAGE: dict[str, Any] = {
    "start": "facade",
    "floor_height": 2.7,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "NONE",
    "roofs": ["GABLE"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "2.7m", "rule": "ground"}, {"size": "~2.7m", "rule": "upper_floor"}]},
        "ground": {"split": "X", "parts": [
            {"size": "~2.6m", "rule": "window_bay"},
            {"size": "1.7m", "rule": "door_bay"},
            {"size": "~2.6m", "rule": "window_bay"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "1.0m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "2.1m", "rule": "DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "X", "parts": [{"size": "~2.8m", "rule": ["window_bay", "blank_bay", "window_bay"]}]},
        "blank_bay": {"split": "X", "parts": [{"size": "1r", "rule": "WALL"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "1.0m", "rule": "window_column"},
            {"size": "1r", "rule": "WALL"}]},
        "window_column": {"split": "Y", "parts": [
            {"size": "0.9m", "rule": "WALL"},
            {"size": "1.2m", "rule": "WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

#: The built-in facade styles, by name.
STYLES: dict[str, dict[str, Any]] = {"VICTORIAN": _VICTORIAN, "MODERN": _MODERN, "EAST_ASIAN": _EAST_ASIAN,
                                     "GOTHIC": _GOTHIC, "INDUSTRIAL": _INDUSTRIAL, "COTTAGE": _COTTAGE}
