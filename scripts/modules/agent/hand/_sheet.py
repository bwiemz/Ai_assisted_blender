# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A great lock of hair as studios model it: one sheet, full across all of its width, that parts into tips further down.

Tips drawn as locks of their own, side by side, are a row of ropes: each has its own light side and its own dark one. Here they
share one form down to where they part, with no more than a shallow furrow between them, so that light falls over them as over
one thing, and only their ends are apart.
"""

from __future__ import annotations

__all__ = ("rounded", "sheet")

from typing import TYPE_CHECKING, Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ._work import Work, box_of

if TYPE_CHECKING:
    from ._build import Build

Floats = npt.NDArray[np.float64]

_ACROSS = 9  # vertices across each tip
_ROUND = 0.55  # how much of the head's roundness is in the shading of its hair


def _soft(x: Any) -> Any:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _slender(x: Any) -> Any:
    """How wide a tip still is from where it parts, 0, to its end, 1: a brush leaves it so, and one that narrows evenly is a knife."""
    x = np.clip(x, 0.0, 1.0)
    return 0.45 * (1.0 - x ** 1.55) + 0.55 * (0.5 + 0.5 * np.cos(np.pi * x)) ** 0.8


def sheet(build: Build, frame: tuple[Floats, Floats, Floats, Floats], half: Floats, deep: Floats, reach: Floats, part: Floats,
          columns: tuple[float, float], rng: np.random.Generator) -> None:
    """Sweep one sheet along a line: ``reach`` how far along it each tip ends, from left to right as it hangs, and ``part`` where
    each two of them part, 0 to 1. A closed form, hollow behind."""
    line, _tangent, side, out = frame
    rows, count = len(line), len(reach)
    every = np.arange(rows, dtype=np.float64)
    notch = np.clip(np.round(part * (rows - 1)), 1, rows - 3).astype(int)
    lowest = int(notch.max())
    # A long tip is a little wider than a short one.
    share = 0.7 + 0.6 * reach / float(reach.max()) + 0.3 * (rng.random(count) - 0.5)
    border = np.concatenate(([-1.0], -1.0 + 2.0 * np.cumsum(share) / share.sum()))
    border[-1] = 1.0
    width = 0.5 * np.diff(border)
    v: Floats = np.sin(np.linspace(-0.5 * np.pi, 0.5 * np.pi, _ACROSS))
    right = 0.5 * (1.0 + v)
    fronts: list[Floats] = []
    backs: list[Floats] = []
    flows: list[Floats] = []
    begin, most = float(rng.uniform(1.0, 50.0)), float(half.max())
    gone = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    for k in range(count):
        last = max(float(reach[k]) * (rows - 1), lowest + 1.5)
        at = np.concatenate([every[:lowest + 1], np.linspace(lowest, last, max(4, round(1.5 * (last - lowest)) + 1))[1:]])
        opens = [float(notch[k - 1]) if k else float(notch[0]), float(notch[k]) if k < count - 1 else float(notch[-1])]
        whole_ = max(opens)

        def of(values: Floats, at: Floats = at) -> Floats:
            return np.column_stack([np.interp(at, every, column) for column in values.reshape(rows, -1).T])

        until = np.interp(np.minimum(at, whole_), every, half)
        middle = 0.5 * (border[k] + border[k + 1])
        on = np.clip((at - whole_) / (last - whole_), 0.0, 1.0)
        centre = middle * of(half)[:, 0] + rng.uniform(-0.3, 0.3) * width[k] * until * on ** 2
        slim = [_slender((at - start) / (last - start)) for start in opens]
        x = (centre - width[k] * until * slim[0])[:, None] * (1.0 - right) + (centre + width[k] * until * slim[1])[:, None] * right
        # Its front: the one form of all, with furrows, that turns into one of its own once it is apart.
        thick = np.interp(np.minimum(at, whole_), every, deep)[:, None]
        u = border[k] * (1.0 - right) + border[k + 1] * right
        all_ = thick * np.clip(1.0 - u * u, 0.0, 1.0) ** 0.4
        own_deep = 0.42 * (width[k] * until * np.minimum(*slim))[:, None]
        own = thick * (1.0 - middle * middle) ** 0.4 * (1.0 - 0.4 * on[:, None]) + own_deep * (np.clip(1.0 - v * v, 0.0, 1.0) ** 0.4 - 1.0 + 0.5 * (k % 2))
        free = [_soft((at - start) / (0.4 * (last - start)))[:, None] for start in opens]
        furrows = []
        for j, start, by in ((k - 1, opens[0], 1.0 - right), (k, opens[1], right)):
            inner = 0 <= j < count - 1
            size = 0.16 * (width[j] + width[j + 1]) * until * _soft((at / start - 0.15) / 0.85) if inner else 0.0 * at
            furrows.append(size[:, None] * by ** 5)
        shared = all_ - furrows[0] - furrows[1]
        apart = free[0] * (1.0 - right) + free[1] * right
        front = shared * (1.0 - apart) + own * apart
        # Its back: a little behind, and one with the front where it ends to the sides.
        chord = front[:, :1] * (1.0 - right) + front[:, -1:] * right
        body = 0.75 * np.maximum(front - chord, 0.0) + 0.12 * (width[k] * until)[:, None] * (1.0 - v * v)
        for j, start, by in ((k - 1, opens[0], 1.0 - right), (k, opens[1], right)):
            if 0 <= j < count - 1:
                body = body + 0.3 * thick * np.clip(1.0 - (at / start) ** 4, 0.0, 1.0)[:, None] * by
        base, beside, outward = of(line), of(side), of(out)
        places = base[:, None] + beside[:, None] * x[..., None] + outward[:, None] * front[..., None]
        behind = places - outward[:, None] * body[..., None]
        places[-1] = behind[-1] = places[-1].mean(axis=0)
        fronts.append(places)
        backs.append(behind)
        # How its strands run, and how near the border of its tip each place is: near the root the tips are still one.
        near = np.zeros((len(at), _ACROSS))
        for j, start, by in ((k - 1, opens[0], 1.0 - right), (k, opens[1], right)):
            inner = 0 <= j < count - 1
            near = np.maximum(near, (_soft((at / start - 0.2) / 0.8) if inner else np.ones(len(at)))[:, None] * np.maximum(2.0 * by - 1.0, 0.0) ** 2)
        flows.append(np.stack([np.broadcast_to(begin + most * u, near.shape), np.broadcast_to(np.interp(at, every, gone)[:, None], near.shape), near], axis=-1))

    # One skin: neighbours share their border down to where they part, and front and back every edge.
    size = [len(entry) for entry in fronts]
    first = np.concatenate(([0], np.cumsum(size)))
    ids = np.arange(2 * int(first[-1]) * _ACROSS).reshape(2, -1, _ACROSS)
    front_ = [ids[0, first[k]:first[k + 1]].copy() for k in range(count)]
    back_ = [ids[1, first[k]:first[k + 1]].copy() for k in range(count)]
    for k in range(count):
        front_[k][-1] = back_[k][-1] = front_[k][-1, 0]
        if k:
            upto = int(notch[k - 1])
            front_[k][:upto + 1, 0] = front_[k - 1][:upto + 1, -1]
            back_[k][:upto, 0] = back_[k - 1][:upto, -1]
            back_[k][upto:-1, 0] = front_[k][upto:-1, 0]
        else:
            back_[k][:, 0] = front_[k][:, 0]
        from_ = int(notch[k]) if k < count - 1 else 0
        back_[k][from_:, -1] = front_[k][from_:, -1]
    used, table = np.unique(np.concatenate([entry.ravel() for entry in front_ + back_]), return_inverse=True)
    run = np.concatenate(flows).reshape(-1, 3)
    start = build.add(np.concatenate([np.concatenate(fronts).reshape(-1, 3), np.concatenate(backs).reshape(-1, 3)])[used], np.concatenate([run, run])[used])
    ends = np.concatenate(([0], np.cumsum([entry.size for entry in front_ + back_])))
    tables = [start + table[ends[j]:ends[j + 1]].reshape(-1, _ACROSS) for j in range(2 * count)]
    left, wide = columns[0], columns[1] - columns[0]
    for k in range(count):
        along = np.linspace(0.0, 1.0, size[k])
        a, b = (left + 0.8 * wide * (0.5 + 0.5 * border[j]) for j in (k, k + 1))
        build.grid(tables[k][:, ::-1], (b, 0.1, a, 0.1 + 0.8 * float(reach[k])), across=1.0 - right[::-1], along=along)
        a, b = (left + 0.8 * wide + 0.2 * wide * (0.5 + 0.5 * border[j]) for j in (k, k + 1))
        build.grid(tables[count + k], (a, 0.1, b, 0.1 + 0.8 * float(reach[k])), across=right, along=along)
        a, b = (left + 0.8 * wide * (0.5 + 0.5 * border[j]) for j in (k, k + 1))
        build.grid(np.stack([tables[k][0], tables[count + k][0]])[:, ::-1], (b, 0.06, a, 0.09), across=1.0 - right[::-1])


def rounded(work: Work, obj: bpy.types.Object, head: bpy.types.Object) -> None:
    """Shade hair partly as the head it lies on, so that light and shade fall over all of it in large shapes and not on each lock
    by itself."""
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
