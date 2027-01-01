# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A film of a scene in its own light: a picture for each moment of a camera's way, in which wind, water, clouds and whoever stands there move
(``_live`` has the steps that say how). It is drawn piece by piece, and goes on where it was left off.
"""

from __future__ import annotations

__all__ = ("film", "focused", "reduced")

import json
import math
import os
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path as File
from typing import TYPE_CHECKING, Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import image
from .._eye import Moved, Part, keeping, see
from .._numbers import number, shown, whole
from ._eyes import free, scene_bounds, visible
from ._figure import Figure, worn_by
from ._lit import beside_falls, lit
from ._live import IDLE, idles
from ._moving import SWAYS, WIND, at, forget, sway, wind_of
from ._moving import seconds as moment
from ._path import Path
from ._picture import whole_skin

if TYPE_CHECKING:
    from .._eye import Sight

Floats = npt.NDArray[np.float64]
Picture = npt.NDArray[np.float32]

_SENSOR = 36.0  # mm: how wide the film in a camera is that a lens is told for
_KEPT_SHARP = 0.35  # of what a lens blurs far off: whoever it is focused on is sharp from nose to back
_UNSEEN = 0.25  # pixels: a blur that is no wider is left out
_LEVELS = (0.3, 1.0)  # of the widest blur: what lies between two is mixed of them
_WIDEST = 5760  # pixels: a picture as it is drawn, before it is made smaller
_LONGEST = 100_000  # pictures
_TOLD = "film.json"  # in the folder: what its pictures are of
_SHEET = (4, 3)  # pictures of the film side by side, and over each other
_FLIES = ("FLIES", "BLOWN")
_GIVEN_UP = (60.0, 10.0)  # seconds, and of the time that a picture takes: a Blender that has worked on one for longer has ended without it


# -- A film ---------------------------------------------------------------------------------------


def film(way: Sequence[Mapping[str, Any]], folder: str, *, size: Sequence[int] = (1280, 720), fps: float = 24.0, finer: float = 1.5,
         focus: Sequence[float] | str | None = None, stop: float = 4.0, until: float | None = None, share: Sequence[int] = (0, 1),
         seconds: float | None = None) -> dict[str, Any]:
    """``hand.film``."""
    path = Path(_keys(way))
    wide, tall = _size(size)
    rate = number(fps, "fps", low=1.0, high=240.0)
    fine = number(finer, "finer", low=1.0, high=4.0)
    if wide * fine > _WIDEST:
        raise ValueError(f"finer: a picture {wide} wide can be drawn at most {_WIDEST / wide:.3g} times as fine")
    opened = number(stop, "stop", low=0.5, high=64.0)
    sharp = None if focus is None else _place(focus)
    if isinstance(share, str) or len(share) != 2:
        raise ValueError(f"share must be [which, of how many], as [0, 2] and [1, 2] for two Blenders, not {shown(share)}")
    many_of = whole(share[1], "share", low=1, high=1000)
    which = whole(share[0], "share", low=0, high=many_of - 1)
    time_left = None if seconds is None else number(seconds, "seconds", low=0.0, high=1e7)
    if bpy.context.mode != 'OBJECT':
        raise ValueError("a film is drawn in Object Mode: switch to it first")
    begun = time.monotonic()
    total = max(1, round(path.lasts * rate))
    if total > _LONGEST:
        raise ValueError(f"that are {total} pictures; {_LONGEST} is the most")
    there = File(folder).expanduser()
    there.mkdir(parents=True, exist_ok=True)
    _same(there, {"way": path.keys, "size": [wide, tall], "fps": rate, "finer": fine, "focus": None if sharp is None else sharp.tolist(), "stop": opened,
                  "wind": bpy.context.scene.get(WIND), "idle": [[obj.name, obj[IDLE]] for obj in bpy.context.scene.objects if IDLE in obj]})
    last = total if until is None else min(total, max(1, round(number(until, "until", low=0.0, high=1e6) * rate)))
    missing = [k for k in _order(last, which, many_of) if not _file(there, k).exists()]
    drawn, each = 0, 0.0
    notes: list[str] = []
    if missing:
        wind = wind_of(bpy.context.scene)
        figures = _figures(there, wind, total, rate, notes)
        lively = {uid for figure in figures for uid in figure.worn}
        lively |= {obj.session_uid for obj in visible() if isinstance(told := obj.get(SWAYS), str) and json.loads(told)[0] in _FLIES}
        eye = np.zeros(3)

        def move(part: Part) -> Moved | None:
            for figure in figures:
                if (moved := figure.moved(part)) is not None:
                    return moved
            return sway(part, wind, moment(), eye)

        started = time.monotonic()
        forget()
        try:
            with keeping(move, lively):
                for k in missing:
                    if time_left is not None and drawn and time.monotonic() - begun + each > time_left:
                        break
                    if many_of > 1 and not _begun(there, k, each):
                        continue
                    try:
                        now = path.at(k / rate)
                        eye[:] = now["stand"]
                        away = None if sharp is None else float(np.linalg.norm(sharp - eye))
                        with at(k / rate):
                            top = _drawn(now, wide, tall, fine, away, opened)
                        _put(there, k, top)
                    finally:
                        _claim(there, k).unlink(missing_ok=True)
                    drawn += 1
                    each = (time.monotonic() - started) / drawn
        finally:
            forget()
    left = sum(not _file(there, k).exists() for k in range(total))
    joined = None if left else _joined(there, rate, notes)
    return {"pictures": total, "drawn": drawn, "left": left, "each": round(each, 2), "folder": str(there), "film": joined,
            "picture": _sheet(there, total), "notes": notes}


def _keys(way: object) -> list[dict[str, Any]]:
    text = "way must be [{\"at\": seconds, \"stand\": [x, y, z], \"toward\": [x, y, z], \"lens\": mm}, ...]"
    if isinstance(way, (str, Mapping)) or not isinstance(way, Sequence):
        raise TypeError(f"{text}, not {shown(way)}")
    out: list[dict[str, Any]] = []
    for k, key in enumerate(way):
        if not isinstance(key, Mapping):
            raise TypeError(f"{text}; its number {k + 1} is {shown(key)}")
        entry = cast("Mapping[str, Any]", key)
        if unknown := sorted(set(entry) - {"at", "stand", "toward", "lens"}):
            raise ValueError(f"{text}; its number {k + 1} has {', '.join(unknown)}")
        if lacking := [name for name in ("at", "stand", "toward") if name not in entry]:
            raise ValueError(f"{text}; its number {k + 1} lacks {', '.join(lacking)}")
        made: dict[str, Any] = {"at": number(entry["at"], "way: at", low=0.0, high=1e6), "stand": _place(entry["stand"]).tolist(), "toward": _place(entry["toward"]).tolist()}
        if entry.get("lens") is not None:
            made["lens"] = number(entry["lens"], "way: lens", low=1.0, high=1000.0)
        out.append(made)
    if out and out[0]["at"] != 0.0:
        raise ValueError(f"way: a film begins at second 0, not at {out[0]['at']:g}")
    return out


def _place(value: object) -> Floats:
    """A place in the world, or the middle of a thing by its name."""
    if isinstance(value, str):
        obj = bpy.data.objects.get(value)
        if obj is None:
            raise ValueError(f"there is no object {value!r}")
        bounds = scene_bounds([obj])
        return np.array(obj.matrix_world.translation[:]) if bounds is None else 0.5 * (bounds[0] + bounds[1])
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3:
        raise TypeError(f"a place is [x, y, z] in metres, or an object's name, not {shown(value)}")
    return np.array([number(v, "a place") for v in value])


def _size(value: object) -> tuple[int, int]:
    if isinstance(value, str) or not isinstance(value, Sequence) or len(value) != 2:
        raise ValueError(f"size must be [width, height], not {shown(value)}")
    wide, tall = (whole(v, "size", low=16, high=3840) for v in value)
    if wide % 2 or tall % 2:
        raise ValueError(f"size: a film's width and height are even numbers, not {wide} by {tall}")
    return wide, tall


def _same(folder: File, asked: dict[str, Any]) -> None:
    """A folder holds one film: with another way or size its pictures would not fit together."""
    told = folder / _TOLD
    if told.exists():
        had = json.loads(told.read_text(encoding="utf-8"))
        if other := [key for key in asked if had.get(key) != asked[key]]:
            raise ValueError(f"folder: {folder} holds a film with another {', '.join(other)}; give another folder, or empty this one")
    else:
        # Several Blenders begin at once: none may find half of it.
        beside = folder / f".{_TOLD}.{os.getpid()}"
        _ = beside.write_text(json.dumps(asked), encoding="utf-8")
        os.replace(beside, told)


def _file(folder: File, k: int) -> File:
    return folder / f"{k:05d}.png"


def _order(total: int, which: int, many_of: int) -> list[int]:
    """One Blender's own pictures, from the first on, then those of the others, from their last back: whoever is done helps, and meets them late."""
    own, *others = (range(total * each // many_of, total * (each + 1) // many_of) for each in ((which + k) % many_of for k in range(many_of)))
    return [*own, *(k for other in others for k in reversed(other))]


def _claim(folder: File, k: int) -> File:
    return folder / f".{k:05d}.begun"


def _begun(folder: File, k: int, each: float) -> bool:
    """Say that picture ``k`` is worked on here. False: it is there, or another Blender is at it (if both should draw it, only time is lost)."""
    if _file(folder, k).exists():
        return False
    claim = _claim(folder, k)
    least, times = _GIVEN_UP
    try:
        if time.time() - claim.stat().st_mtime > max(least, times * each):
            claim.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    try:
        claim.touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def _put(folder: File, k: int, top: Picture) -> None:
    """Write a picture so that whoever finds it finds all of it."""
    beside = folder / f".{k:05d}.{os.getpid()}.png"
    _ = image.write(beside, top, origin="TOP")
    os.replace(beside, _file(folder, k))


def _figures(folder: File, wind: Any, total: int, rate: float, notes: list[str]) -> list[Figure]:
    """Those who wait in the scene, and how their hair and clothes hang through the film: worked out once, and kept beside its pictures."""
    out: list[Figure] = []
    for rig in bpy.context.scene.objects:
        if rig.type != 'ARMATURE' or (told := idles(rig, total / rate)) is None:
            continue
        worn = worn_by(rig)
        if not worn:
            notes.append(f"{rig.name!r} waits, but nothing of its figure shows")
            continue
        figure = Figure(rig, worn, wind, looks=told["looks"], blinks=told["blinks"], much=told["much"])
        for number_, (net, _weights, _kind) in enumerate(figure.nets):
            kept = folder / f"hangs{len(out)}_{number_}.npy"
            if kept.exists() and (found := np.load(kept)).shape == (total, len(net.places), 3):
                net.film, net.fps = found, rate
        if any(net.film.shape != (total, len(net.places), 3) for net, _weights, _kind in figure.nets):
            _ = figure.play(total, rate)
            for number_, (net, _weights, _kind) in enumerate(figure.nets):
                beside = folder / f".hangs{len(out)}_{number_}.{os.getpid()}.npy"
                np.save(beside, net.film)
                os.replace(beside, folder / f"hangs{len(out)}_{number_}.npy")
        out.append(figure)
    return out


def _drawn(now: Mapping[str, Any], wide: int, tall: int, fine: float, away: float | None, stop: float) -> Picture:
    view = free(np.array(now["stand"]), np.array(now["toward"]), now["lens"], round(wide * fine), round(tall * fine))
    sight = see(view, only=beside_falls(None), extra=whole_skin)
    top = lit(sight, None)
    if away is not None:
        focused(sight, top, away, now["lens"], stop)
    return reduced(top, wide, tall)


def _joined(folder: File, rate: float, notes: list[str]) -> str | None:
    """The pictures as one film, where the machine has ffmpeg."""
    out, beside = folder / "film.mp4", folder / f".film.{os.getpid()}.mp4"
    command = ["-y", "-loglevel", "error", "-framerate", f"{rate:g}", "-i", str(folder).replace("%", "%%") + "/%05d.png", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(beside)]
    program = shutil.which("ffmpeg")
    if program is None:
        notes.append("all pictures are there; this machine has no ffmpeg to join them: ffmpeg " + " ".join([*command[3:-1], str(out)]))
        return None
    done = subprocess.run([program, *command], capture_output=True, text=True, check=False)
    if done.returncode:
        notes.append(f"all pictures are there, but ffmpeg could not join them: {done.stderr.strip()[-300:]}")
        beside.unlink(missing_ok=True)
        return None
    os.replace(beside, out)
    return str(out)


def _sheet(folder: File, total: int) -> str:
    """A dozen of the film's pictures on one, from its beginning to its end, those that are there."""
    have = [k for k in range(total) if _file(folder, k).exists()]
    across, over = _SHEET
    if not have:
        return ""
    chosen = [have[round(v)] for v in np.linspace(0, len(have) - 1, min(across * over, len(have)))]
    full = [np.asarray(image.read(_file(folder, k), origin="TOP"), dtype=np.float32)[..., :3] for k in chosen]
    wide = min(384, full[0].shape[1])
    small = [reduced(entry, wide, max(1, round(wide * entry.shape[0] / entry.shape[1]))) for entry in full]
    rows = [np.concatenate((small[k:k + across] + [np.zeros_like(small[0])] * across)[:across], axis=1) for k in range(0, len(small), across)]
    out = np.concatenate(rows, axis=0)
    path = folder / "sheet.png"
    _ = image.write(path, np.concatenate([out, np.ones_like(out[..., :1])], axis=2), origin="TOP")
    return str(path)


# -- A lens ---------------------------------------------------------------------------------------


def focused(sight: Sight, picture: Picture, away: float, lens: float, stop: float) -> None:
    """Blur what lies well behind ``away`` metres as a lens of ``lens`` mm at f/``stop`` does. What is nearer stays as it is."""
    view, millimetres = sight.view, 1000.0 * away
    widest = lens / stop * lens / max(millimetres - lens, lens) / _SENSOR * view.width  # pixels across, of a light at the horizon
    if widest < _UNSEEN or not view.perspective:
        return
    behind = np.where(sight.part >= 0, 1.0 - away / np.maximum(sight.depth, 1e-6), 1.0)
    much = np.clip((behind - _KEPT_SHARP) / (1.0 - _KEPT_SHARP), 0.0, 1.0).astype(np.float32)
    if not (much > 0.0).any():
        return
    # Only what is blurred is spread: nothing of her hair gets into the sky round it.
    light = picture[..., :3] ** 2.2
    layer = np.concatenate([light, np.ones_like(light[..., :1])], axis=2) * np.minimum(4.0 * much, 1.0)[..., None]
    before, level = light, 0.0
    out = light.copy()
    for share in _LEVELS:
        spread = _spread(layer, 0.5 * share * widest)
        blurred = spread[..., :3] / np.maximum(spread[..., 3:], 1e-6)
        blurred = np.where(spread[..., 3:] > 1e-4, blurred, light)
        here = (much > level) & (much <= share)
        mixed = ((much - level) / (share - level))[..., None]
        out[here] = (before + mixed * (blurred - before))[here]
        before, level = blurred, share
    picture[..., :3] = np.maximum(out, 0.0) ** (1.0 / 2.2)


def _spread(layer: Picture, radius: float) -> Picture:
    """Each pixel spread over a round of ``radius`` pixels, nearly: three means over lines, drawn at a smaller size where that shows no difference.
    It is as wide as is asked, by parts of a pixel too: in a film the blur goes away little by little, and does not stay and then end."""
    each = max(int(radius / 5.0), 1)
    tall, wide = layer.shape[0], layer.shape[1]
    small = layer if each == 1 else _shrunk(layer, each)
    # How far it spreads, squared, less what being made smaller and larger again has spread already.
    done = 0.0 if each == 1 else (each * each - 1.0) / 12.0 + each * each / 6.0
    reach = _reach((0.5 * radius * radius - done) / (3.0 * each * each))
    for _again in range(3):
        for axis in (0, 1):
            small = _mean(small, reach, axis)
    if each == 1:
        return small
    rows, columns = (np.clip((np.arange(many) + 0.5) / each - 0.5, 0.0, have - 1.0) for many, have in ((tall, small.shape[0]), (wide, small.shape[1])))
    return _drawn_between(_drawn_between(small, rows, 0), columns, 1)


def _reach(square: float) -> float:
    """How many neighbours to each side a mean takes in, the last one by a part of it, to spread things by ``square`` pixels squared."""
    full = int((math.sqrt(1.0 + 12.0 * square) - 1.0) / 2.0)
    inner = full * (full + 1) * (2 * full + 1) / 3.0
    return full + (square * (2 * full + 1) - inner) / (2.0 * ((full + 1) ** 2 - square))


def _shrunk(layer: Picture, each: int) -> Picture:
    tall, wide = (-(-many // each) for many in layer.shape[:2])
    full = np.pad(layer, ((0, tall * each - layer.shape[0]), (0, wide * each - layer.shape[1]), (0, 0)), mode="edge")
    return full.reshape(tall, each, wide, each, -1).mean(axis=(1, 3), dtype=np.float32)


def _mean(layer: Picture, reach: float, axis: int) -> Picture:
    lines, full = np.moveaxis(layer, axis, 0), int(reach)
    part, many = reach - full, lines.shape[0]
    padded = np.concatenate([np.repeat(lines[:1], full + 1, axis=0), lines, np.repeat(lines[-1:], full + 1, axis=0)])
    inner: Any = lines
    if full:
        summed = np.cumsum(padded, axis=0, dtype=np.float64)
        inner = summed[2 * full + 1:2 * full + 1 + many] - summed[:many]
    out = (inner + part * (padded[:many] + padded[2 * full + 2:])) / (2 * full + 1 + 2.0 * part)
    return np.moveaxis(out.astype(np.float32), 0, axis)


def _drawn_between(values: Picture, at: Any, axis: int) -> Picture:
    low = np.minimum(at.astype(np.intp), max(values.shape[axis] - 2, 0))
    high = np.minimum(low + 1, values.shape[axis] - 1)
    share = (at - low).astype(np.float32).reshape([-1 if k == axis else 1 for k in range(3)])
    return np.take(values, low, axis=axis) * (1.0 - share) + np.take(values, high, axis=axis) * share


# -- Sizes ----------------------------------------------------------------------------------------


def reduced(picture: Picture, wide: int, tall: int) -> Picture:
    """A picture at a smaller size: each pixel the mean of what it covers, and a little of what lies round it."""
    out = picture
    for axis, many in ((0, tall), (1, wide)):
        have = out.shape[axis]
        if have == many:
            continue
        ratio = have / many
        centres = (np.arange(many) + 0.5) * ratio
        reach = 1.35 * ratio  # a kernel of three humps, crisp and without rings to speak of
        first = np.ceil(centres - reach - 0.5).astype(np.intp)
        taps = int(np.ceil(2.0 * reach)) + 1
        found = np.zeros([many if k == axis else out.shape[k] for k in range(3)], dtype=np.float32)
        total = np.zeros(many)
        for tap in range(taps):
            off = (first + tap + 0.5 - centres) / ratio
            weight = np.where(np.abs(off) < 1.35, np.sinc(off) * np.sinc(off / 1.35), 0.0)
            total += weight
            found += np.take(out, np.clip(first + tap, 0, have - 1), axis=axis) * weight.astype(np.float32).reshape([-1 if k == axis else 1 for k in range(3)])
        out = found / total.astype(np.float32).reshape([-1 if k == axis else 1 for k in range(3)])
    return np.clip(out, 0.0, 1.0)
