# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The steps that say what moves in a film: the wind, what it takes hold of, and how somebody stands there and waits. They write it down with the scene;
its pictures stay still, and ``film`` (``_film``) shows it.
"""

from __future__ import annotations

__all__ = ("IDLE", "idle", "idles", "sway", "wind")

import itertools
import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from ..schema import suggest
from ._eyes import things
from ._figure import HELD, NEEDS, SHUT, worn_by
from ._moving import KINDS, SWAYS, WIND, Wind, wind_of
from ._pose import _figure as figure_of  # pyright: ignore[reportPrivateUsage]
from ._work import Work, path_arg

Floats = npt.NDArray[np.float64]

#: The skeleton's property with how its figure waits, as JSON.
IDLE = "agent_hand_idle"
_ALL = (*KINDS, "HAIR", "CLOTH")


def wind(work: Work, *, toward: object = None, much: float | None = None, gusts: float | None = None, speed: float | None = None) -> dict[str, Any]:
    """Set the wind of the scene: which way it goes, how strong it is, and how its gusts run over the land."""
    scene = bpy.context.scene
    old = wind_of(scene)
    if toward is None:
        way = old.toward
    else:
        spots = path_arg(toward, "toward", least=2)
        if len(spots) != 2:
            raise ValueError("toward must be two pixels on the ground, [[x, y], [x, y]]: it blows from the first to the second")
        places = work.places(spots, None)[0]
        if not np.isfinite(places).all():
            raise ValueError("toward: one of its pixels is on the sky; give two on the ground")
        level = places[1, :2] - places[0, :2]
        long = float(np.linalg.norm(level))
        if long < 1e-9:
            raise ValueError("toward: both pixels are the same place on the ground")
        way = (round(float(level[0]) / long, 5), round(float(level[1]) / long, 5))
    made = Wind(way, old.much if much is None else number(much, "much", low=0.0, high=2.0),
                old.gusts if gusts is None else number(gusts, "gusts", low=0.01, high=1e5),
                old.speed if speed is None else number(speed, "speed", low=0.0, high=1e4))
    work.write(scene, WIND, json.dumps({"toward": list(made.toward), "much": made.much, "gusts": made.gusts, "speed": made.speed}))
    if made.much > 0.0 and not any(SWAYS in obj for obj in scene.objects):
        work.note("nothing here moves in it yet: 'sway' says what does")
    return {"wind": {"toward": list(made.toward), "much": made.much, "gusts": made.gusts, "speed": made.speed}}


def sway(work: Work, *, kind: str, much: float = 1.0, on: str | None = None) -> dict[str, Any]:
    """Say what a thing does in the wind."""
    name = str(kind).upper()
    if name not in (*_ALL, "STILL"):
        raise ValueError(f"kind must be one of {', '.join(_ALL)}, or STILL, not {shown(kind)}{suggest(name, (*_ALL, 'STILL'))}")
    if on is None and work.on is None:
        raise ValueError("on: name the thing that moves, or several (\"Grass*\")")
    obj = work.named(on if on is not None else work.on)
    if obj.type != 'MESH':
        raise ValueError(f"on: {obj.name!r} is no mesh")
    if name in {"HAIR", "CLOTH"} and _skeleton(obj) is None:
        raise ValueError(f"{name} moves with the figure that wears it, and {obj.name!r} is worn by none: tie it with 'pose' and 'wear', or let it be HANGS")
    share = number(much, "much", low=0.0, high=10.0)
    work.write(obj, SWAYS, None if name == "STILL" else json.dumps([name, share]))
    work.touch(obj, moved=False)
    return {"on": obj.name, "kind": name}


def _skeleton(obj: bpy.types.Object) -> bpy.types.Object | None:
    found = obj.find_armature()
    above = obj.parent
    while found is None and above is not None:
        found = above if above.type == 'ARMATURE' else None
        above = above.parent
    return found


def idle(work: Work, *, looks: object = None, blinks: object = None, holds: object = None, much: float | None = None, off: bool = False,
         on: str | None = None) -> dict[str, Any]:
    """Let a figure stand and wait: it breathes, its weight goes from hip to hip, it looks about and blinks, and a hand keeps what it holds."""
    rig = figure_of(work, on, None)
    if off:
        work.write(rig, IDLE, None)
        return {"figure": rig.name, "idle": None}
    names = {bone.name for bone in cast(Any, rig.pose).bones}
    if missing := [name for name in NEEDS if name not in names]:
        raise ValueError(f"{rig.name!r} has no bones called {', '.join(missing[:4])}: idle knows skeletons as agent.rig builds them")
    before = rig.get(IDLE)
    kept: dict[str, Any] = {"looks": [], "blinks": None, "much": 1.0}
    if isinstance(before, str):
        kept.update(json.loads(before))
    if looks is not None:
        kept["looks"] = _looks(looks)
    if blinks is not None:
        kept["blinks"] = None if blinks == "AUTO" else _moments(blinks)
    if much is not None:
        kept["much"] = number(much, "much", low=0.0, high=3.0)
    if holds is not None:
        if not isinstance(holds, Mapping):
            raise TypeError(f'holds must be like {{"Staff*": "hand_l"}}, not {shown(holds)}')
        for what, bone in cast("Mapping[object, object]", holds).items():
            if bone not in names or not str(bone).startswith("hand_"):
                raise ValueError(f"holds: {shown(bone)} is no hand of {rig.name!r}{suggest(str(bone), names)}; give hand_l or hand_r")
            for obj in things(what, "holds"):
                work.write(obj, HELD, json.dumps([rig.name, bone]))
    work.write(rig, IDLE, json.dumps(kept))
    worn = worn_by(rig)
    keys = {name for obj in worn for name in getattr(getattr(obj.data, "shape_keys", None), "key_blocks", None) or {}}
    if not keys.issuperset(SHUT) and kept["blinks"] != []:
        work.note(f"it does not blink: its face has no shape keys {' and '.join(SHUT)}; agent.rig.face_shapes makes them")
    if not any(SWAYS in obj for obj in worn):
        work.note("its hair and clothes stay stiff: 'sway' them with kind HAIR and CLOTH")
    return {"figure": rig.name, "idle": kept, "wears": len(worn)}


def _looks(value: object) -> list[list[float]]:
    text = "looks must be [[second, degrees to its left, degrees up], ...]"
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{text}, not {shown(value)}")
    out: list[list[float]] = []
    for look in value:
        if isinstance(look, str) or not isinstance(look, Sequence) or len(look) != 3:
            raise ValueError(f"{text}, not {shown(value)}")
        second, left, up = look
        out.append([number(second, "looks: its second", low=0.0, high=1e5), number(left, "looks: its degrees to the left", low=-75.0, high=75.0),
                    number(up, "looks: its degrees up", low=-40.0, high=40.0)])
    if any(b[0] <= a[0] for a, b in itertools.pairwise(out)):
        raise ValueError("looks: their seconds have to come one after the other")
    return out


def _moments(value: object) -> list[float]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"blinks must be seconds, as [1.2, 4.0], or \"AUTO\", not {shown(value)}")
    return sorted(number(second, "blinks", low=0.0, high=1e5) for second in value)


def idles(rig: bpy.types.Object, lasts: float) -> dict[str, Any] | None:
    """How a skeleton's figure waits, its blinks as moments of a film that ``lasts`` seconds; None for one that does not."""
    told = rig.get(IDLE)
    if not isinstance(told, str):
        return None
    kept = json.loads(told)
    if kept["blinks"] is None:  # each few seconds, now and then twice
        rng, moment, found = np.random.default_rng(11), 1.4, list[float]()
        while moment < lasts:
            found.append(round(moment, 3))
            moment += 0.34 if rng.random() < 0.14 else 2.2 + 3.6 * float(rng.random())
        kept["blinks"] = found
    return kept

