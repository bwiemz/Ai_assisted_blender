# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A rig's retarget chains, for the IK rig, retargeter and Control Rig an engine builds for it (gap
list 6, G65): the body chains ``mocap.characterize`` finds, and the springs' chains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import bpy

from .._numbers import shown
from .._result import returns
from ..mocap.character import FINGERS, Characterization, characterize
from .springbone import _springs  # pyright: ignore[reportPrivateUsage]  (the package's own reader of the springs)

__all__ = ("CHAINS_FORMAT", "export_chains")

#: ``export_chains``' format.
CHAINS_FORMAT = "agent.chains"
#: Each side's word in a chain's name.
_SIDES = {"l": "Left", "r": "Right"}


def _chain(name: str, kind: str, bones: tuple[str, ...], data: bpy.types.Armature, *,
           limb: bool = False) -> dict[str, Any]:
    """One chain from its bones, root to tip; a limb's middle bone and IK goal named too."""
    item: dict[str, Any] = {"name": name, "kind": kind, "start": bones[0], "end": bones[-1]}
    if limb:
        item.update(mid=bones[1], goal=bones[-1])
    end = data.bones[bones[-1]]
    above = [end.name, *(bone.name for bone in end.parent_recursive)]
    if any(bone not in above for bone in bones):
        raise ValueError(f"chain {name!r}: {', '.join(bones)} is not one line of parents from {bones[-1]!r}")
    return item


def _line(data: bpy.types.Armature, start: str, end: str) -> list[str]:
    """The bones from ``end`` up to ``start``, both included (``_chain`` has checked the line)."""
    line = [end]
    bone = data.bones[end]
    while bone.name != start and bone.parent is not None:
        bone = bone.parent
        line.append(bone.name)
    return line


def _body(ch: Characterization, data: bpy.types.Armature) -> list[dict[str, Any]]:
    """The body's chains: spine, neck and head; then each side's clavicle, arm and fingers; then
    each side's leg and toes."""
    chains = [_chain(name, "body", ch.chain(slot), data)
              for name, slot in (("Spine", "spine"), ("Neck", "neck"), ("Head", "head")) if ch.chain(slot)]
    for side, word in _SIDES.items():
        if ch.chain(f"clavicle_{side}"):
            chains.append(_chain(f"{word}Clavicle", "body", ch.chain(f"clavicle_{side}"), data))
        arm = tuple(ch.chain(f"{part}_{side}")[0] for part in ("upperarm", "forearm", "hand"))
        chains.append(_chain(f"{word}Arm", "limb", arm, data, limb=True))
        for finger in FINGERS:
            joints = tuple(bone for joint in (1, 2, 3) for bone in ch.chain(f"{finger}_{side}_{joint}"))
            if joints:
                chains.append(_chain(f"{word}{finger.capitalize()}", "finger", joints, data))
    for side, word in _SIDES.items():
        leg = tuple(ch.chain(f"{part}_{side}")[0] for part in ("thigh", "calf", "foot"))
        chains.append(_chain(f"{word}Leg", "limb", leg, data, limb=True))
        if ch.chain(f"toe_{side}"):
            chains.append(_chain(f"{word}Toe", "body", ch.chain(f"toe_{side}"), data))
    return chains


@returns("format", "version", "target", "root", "chains",
         nested={"chains": ("name", "kind", "start", "end", "mid?", "goal?")})
def export_chains(armature: bpy.types.Object, filepath: str | None = None, *, springs: bool = True) -> dict[str, Any]:
    """
    The retarget chains of ``armature``, for the UE5 import's IK rig, retargeter and Control Rig
    (``tools/agent/unreal/anim.py``; ``agent.export.export_asset(chains=True)`` writes them as
    ``<name>.chains.json``): the hips (``mocap.characterize``'s ``hips`` slot) as the retarget
    root, then each chain with its ``name``, ``kind``, ``start`` and ``end`` bones (root to tip):

    - ``body``: ``Spine``, ``Neck`` (if the rig has one) and ``Head``; each side's clavicle and
      toes (``LeftClavicle``, ``RightToe``, ...), where the rig has them;
    - ``limb``: each side's arm (upper arm to hand) and leg (thigh to foot), also with its
      ``mid`` bone (forearm, calf) and its IK ``goal``, the end bone;
    - ``finger``: each finger the rig has (``LeftThumb`` ... ``RightPinky``), its joints;
    - ``spring``: with ``springs``, each spring (``agent.rig.set_spring``), named
      ``Spring_<name>``, its first joint to its last.

    Every bone of the body chains is a deform bone, as the export writes deform bones only (it
    writes the springs' bones too, with ``springs``). Names are the same for every rig the
    characterization reads, so an engine's retargeter maps one export's chains to another's by
    name.

    :param armature: The armature object.
    :param filepath: Where to write the chains as JSON; None: written nowhere.
    :param springs: Add the springs' chains.
    :return: ``format`` (``agent.chains``), ``version``, ``target`` (``UE5``), ``root`` and
        ``chains``.
    :raises TypeError: For a non-armature, a ``filepath`` that is not a path, or a ``springs``
        that is not true or false.
    :raises ValueError: For a rig ``mocap.characterize`` cannot read, a body chain bone that is
        not a deform bone (named), a chain whose bones are not one line of parents, or a spring
        whose bones are gone. Nothing is written then.
    """
    if not isinstance(cast(object, armature), bpy.types.Object) or not isinstance(armature.data, bpy.types.Armature):
        raise TypeError(f"armature must be an armature object, not {shown(armature)}")
    if filepath is not None and not isinstance(cast(object, filepath), (str, Path)):  # MCP callers send any JSON type
        raise TypeError(f"filepath must be a path, not {shown(filepath)}")
    if not isinstance(cast(object, springs), bool):  # MCP callers send any JSON type
        raise TypeError(f"springs must be true or false, not {shown(springs)}")
    data = armature.data
    ch = characterize(armature)
    root = ch.chain("hips")[0]
    chains = _body(ch, data)
    left_out = sorted({bone for item in chains for bone in _line(data, item["start"], item["end"])
                       if not data.bones[bone].use_deform} | ({root} if not data.bones[root].use_deform else set()))
    if left_out:
        raise ValueError(f"{', '.join(left_out)} of {armature.name!r} are not deform bones: the export leaves them "
                         "out, so no chain can name them (make them deform bones)")
    if springs:
        chains += [_chain(f"Spring_{spring['name']}", "spring", tuple(spring["joints"]), data)
                   for spring in _springs(armature)]
    result: dict[str, Any] = {"format": CHAINS_FORMAT, "version": 1, "target": "UE5", "root": root, "chains": chains}
    if filepath is not None:
        _ = Path(bpy.path.abspath(str(filepath))).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result
