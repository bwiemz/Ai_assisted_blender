# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Hair in clumps, by their tips: a fringe, a side or the back of a head of hair in one step.

Locks drawn one by one part where they should not, and the head shows between them. Here neighbours share their border from the
parting down to where they part, as studios model it, and a second, shorter layer lies under the first.
"""

from __future__ import annotations

__all__ = ("hair",)

from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._faces import merge
from ._make import draw, per_point
from ._work import LOCK, Work, box_of, path_arg, resampled, smoothed

Floats = npt.NDArray[np.float64]

_ROWS = 13  # points along a lock
_ROUND = 0.55  # how much of the head's roundness is in the shading of its hair


def hair(work: Work, *, start: object, tips: object, part: object = 0.6, bend: object = None, lift: float = 6.0, thick: float = 1.0, under: bool = True,
         vary: float = 0.3, strands: int = 0, onto: object = True, name: str = "Hair", colour: object = None, seed: int = 0,
         mirror: object = None) -> dict[str, Any]:
    """A layer of hair from a parting or a whorl: one lock to each tip, side by side without a gap to where they part."""
    ends: Floats = path_arg(tips, "tips")
    roots: Floats = path_arg(start, "start")
    count = len(ends)
    if count > 60:
        raise ValueError(f"tips: {count} locks are more than one step draws; at most 60")
    apart = per_point(part, "part", count, 0.6, low=0.05, high=0.98)
    sway = np.zeros(count) if bend is None else per_point(bend, "bend", count, 0.0, low=-2.0, high=2.0)
    off = number(lift, "lift", low=-1e4, high=1e4)
    full = number(thick, "thick", low=0.05, high=10.0)
    loose = number(vary, "vary", low=0.0, high=1.0)
    more = whole(strands, "strands", low=0, high=24)
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    noise = np.random.default_rng(whole(seed, "seed", low=0, high=10**6))

    line: Floats = smoothed(roots) if len(roots) > 2 else roots
    across: Floats = resampled(line, max(float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) / 200.0, 0.01))[0] if len(line) > 1 else line

    def root(share: Floats) -> Floats:
        at = np.clip(share, 0.0, 1.0) * (len(across) - 1)
        each = np.arange(len(across), dtype=np.float64)
        return np.column_stack([np.interp(at, each, across[:, k]) for k in range(2)])

    # Where each border between two locks starts and where it would end, halfway between their tips; one more on either side.
    shares = np.linspace(0.0, 1.0, count + 1)
    if count > 1:
        middle = 0.5 * (ends[1:] + ends[:-1])
        lower: Floats = np.concatenate([(1.5 * ends[0] - 0.5 * ends[1])[None], middle, (1.5 * ends[-1] - 0.5 * ends[-2])[None]])
    else:
        aside = np.array((0.22 * float(np.linalg.norm(ends[0] - roots.mean(axis=0))), 0.0))
        lower = np.concatenate([ends - aside, ends + aside])
    step: Floats = np.linalg.norm(np.diff(lower, axis=0), axis=1)
    if count > 1:
        jitter = 0.35 * loose * (noise.random(count + 1) - 0.5)
        jitter[[0, -1]] = 0.0
        lower = lower + jitter[:, None] * cast(Floats, np.gradient(lower, axis=0))
    # Hair left to itself falls in soft waves: neighbours nearly together, and every tip flicks the way its lock leaves the middle.
    wave = np.zeros(count)
    if bend is None:
        aside_ = ends[:, 0] - float(roots[:, 0].mean())
        sway = 0.55 * np.clip(aside_ / max(float(np.abs(aside_).max()), 1.0), -1.0, 1.0) + 0.5 * loose * (noise.random(count) - 0.5)
        wave = np.where(sway < 0.0, -1.0, 1.0) * (0.6 + 0.6 * loose * noise.random(count))
    borders = _fallen(root(shares), lower, _between(sway), _between(wave))
    middles = _fallen(root(0.5 * (shares[1:] + shares[:-1])), ends, sway, wave)
    made: list[str] = []
    layers: list[tuple[Floats, Floats, Floats, float, float]] = [(middles, borders, apart, off, 1.0)]
    if under and count > 1:  # its tips are at the borders, a little lower than where the locks above part
        short = 0.5 * (apart[1:] + apart[:-1])
        reach = np.clip(short + (1.0 - short) * (0.45 + 0.3 * loose * (noise.random(count - 1) - 0.5)), 0.0, 1.0)
        layers.insert(0, (_cut(borders[1:-1], reach), middles, np.clip(short / np.maximum(reach, 1e-3) * 0.95, 0.05, 0.9), 0.35 * off, 0.8))
    at = np.linspace(0.0, 1.0, _ROWS)
    told_ = len(work.notes)
    for level, (runs, edges, where, height, flat) in enumerate(layers):
        for k, run in enumerate(runs):
            wide: Floats = np.linalg.norm(edges[k + 1] - edges[k], axis=1)
            tip = np.clip((at - where[k]) / (1.0 - where[k]), 0.0, 1.0)
            # Full to where it parts, and then slender as a brush leaves a stroke: a tip that narrows evenly is a knife.
            slender = 0.45 * (1.0 - tip ** 1.55) + 0.55 * (0.5 + 0.5 * np.cos(np.pi * tip)) ** 0.8
            half: Floats = wide * (1.5 - 0.34 * np.minimum(at / 0.45, 1.0) - 0.10 * tip) * slender
            half[0] = max(half[0], 0.12 * float(half.max()))
            over = (0.5 * (k % 2) + 0.35 * loose * float(noise.random())) * 0.10 * float(half.max())
            raised = height + over
            # It grows out of the head, side by side with the next: one that is higher from its root on comes through them with a blunt end.
            rise = np.clip((at - 0.1) / max(float(where[k]) - 0.1, 0.1), 0.0, 1.0)
            flush = -(height + 0.3 * float(half[0])) * np.clip(1.0 - at / 0.3, 0.0, 1.0) ** 1.5 - over * (1.0 - rise * rise * (3.0 - 2.0 * rise))
            grown = np.clip(at / 0.6, 0.0, 1.0)  # smooth over the crown, and full where they part
            deep: Floats = 0.42 * full * flat * half * (0.1 + 0.9 * grown * grown * (3.0 - 2.0 * grown))
            told = draw(work, path=np.column_stack([run, flush]).tolist(), width=half.tolist(), thick=deep.tolist(), section="LOCK", ends=("ROUND", "POINT"), onto=onto,
                        lift=raised, strands=more if level == len(layers) - 1 else 0, name=f"{name} {len(made)}", colour=colour, mirror=mirror)
            made.append(str(told["made"]))
    del work.notes[told_:]  # what `draw` says of a path and a width is of no use to one who gave tips
    free = (1.0 - apart) * np.linalg.norm(np.diff(middles, axis=1), axis=2).sum(axis=1)
    if count > 1 and len(leaves := np.flatnonzero(free < 1.2 * step)):
        work.note(f"tips: {', '.join(str(k) for k in leaves.tolist())} (from 0) will look like broad leaves: what hangs free of each is no longer than it is wide; "
                  + "put more tips there, closer together, or make `part` smaller")
    obj = bpy.data.objects[made[0]]
    if len(made) > 1:
        _ = merge(work, op="JOIN", on=made[0], with_=made[1:])
        obj = bpy.data.objects[made[0]]
    obj.name = name
    obj[LOCK] = True
    if onto is not None and onto is not False:
        _rounded(work, obj, work.target(across[:1], None if onto is True else str(onto), edit=False))
    work.marks.append(across)
    mesh = cast(bpy.types.Mesh, obj.data)
    return {"made": obj.name, "locks": len(made), "faces": len(mesh.polygons), "apart": round(float(np.median(step)), 1)}


def _between(values: Floats) -> Floats:
    """What each lock has, for the borders between them and at either end."""
    return np.concatenate([values[:1], 0.5 * (values[1:] + values[:-1]), values[-1:]])


def _fallen(roots: Floats, tips: Floats, sway: Floats, wave: Floats) -> Floats:
    """The ways of hair from its roots to its tips: aside first, then down, as it falls from a parting; ``sway`` bends it to
    the right, or below 0 to the left, out and back again, and ``wave`` its lower half once more, tip and all. Locks x points x 2."""
    t = np.linspace(0.0, 1.0, _ROWS)[None, :, None]
    way = tips - roots
    first = roots + way * (0.52, 0.20)
    second = roots + way * (0.94, 0.62)
    line = (1 - t) ** 3 * roots[:, None] + 3 * (1 - t) ** 2 * t * first[:, None] + 3 * (1 - t) * t ** 2 * second[:, None] + t ** 3 * tips[:, None]
    aside = np.column_stack([-way[:, 1], way[:, 0]])
    aside = aside * np.where(aside[:, :1] < 0.0, -1.0, 1.0)
    low = np.clip((t - 0.35) / 0.65, 0.0, 1.0)
    off = 0.16 * sway[:, None, None] * np.sin(np.pi * t * 1.25) - 0.07 * wave[:, None, None] * np.sin(1.5 * np.pi * low)
    return line + (off - off[:, -1:] * t ** 2) * aside[:, None]  # and it ends at its tip


def _cut(lines: Floats, reach: Floats) -> Floats:
    """The first part of each line, with as many points."""
    at = np.linspace(0.0, 1.0, _ROWS)[None] * reach[:, None] * (_ROWS - 1)
    each = np.arange(_ROWS, dtype=np.float64)
    out = np.empty((len(lines), _ROWS, 2))
    for k, line in enumerate(lines):
        for axis in range(2):
            out[k, :, axis] = np.interp(at[k], each, line[:, axis])
    return out


def _rounded(work: Work, obj: bpy.types.Object, head: bpy.types.Object) -> None:
    """Shade the locks partly as the head they lie on, so that light and shade fall over all of the hair in large shapes and
    not on each lock by itself."""
    mesh = cast(bpy.types.Mesh, obj.data)
    low, high = box_of(head)
    middle = 0.5 * (low + high)
    places = work.world(obj, mesh) - middle
    places[:, 2] = np.maximum(places[:, 2], 0.0)  # below the head it faces away from the neck
    round_: Floats = places / np.maximum(np.linalg.norm(places, axis=1, keepdims=True), 1e-9)
    turn = np.array(cast(Any, obj.matrix_world.to_3x3()), dtype=np.float64)
    round_ = round_ @ turn
    round_ /= np.maximum(np.linalg.norm(round_, axis=1, keepdims=True), 1e-12)
    mesh.shade_smooth()
    count = len(mesh.loops)
    verts, own = np.empty(count, dtype=np.int32), np.empty(3 * count, dtype=np.float32)
    cast(Any, mesh.loops).foreach_get("vertex_index", verts)
    cast(Any, mesh.corner_normals).foreach_get("vector", own)
    own_ = own.reshape(-1, 3).astype(np.float64)
    outer = np.clip(np.einsum("nk,nk->n", own_, round_[verts]) + 0.4, 0.0, 1.0)[:, None]  # what faces the head stays as it is
    mixed = own_ + (_ROUND * outer / (1.0 - _ROUND)) * round_[verts]
    mixed /= np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1e-9)
    mesh.normals_split_custom_set(mixed.tolist())
