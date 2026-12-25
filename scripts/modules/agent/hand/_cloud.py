# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that paints a cloud on the sky, as background painters build one: billows on billows, those
behind first, each lit from where the scene's light stands and going over into shade below, on a flat foot that fades.
"""

from __future__ import annotations

__all__ = ("cloud",)

import math
from dataclasses import dataclass, field
from typing import Any, cast, override

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._lit import light_of
from ._paint import Cover, Ink, noise_at, on_sky
from ._sky import painted_sky
from ._work import Work, check_colour, linear, path_arg, resampled, smoothed

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]

KINDS = ("BILLOW", "WISP")
_WIDEST = 2600  # pixels of the picture a cloud is painted in, before it goes on the sky


@dataclass(eq=False)
class _Painted(Ink):
    """Paint whose colour is another at every place: a picture of its own over the view."""

    layers: tuple[Cover, ...] = field(default=())

    @override
    def colour(self, spots: Floats) -> Floats:
        return np.column_stack([layer.at(spots) for layer in self.layers])


def cloud(work: Work, *, path: object, high: object = None, kind: str = "BILLOW", colour: object = "#fffdf8", shade: object = "#a7bfe8",
          opacity: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Paint a cloud on the sky that stands on a line."""
    if painted_sky() is None:
        raise ValueError("cloud: the scene has no sky to paint; make one first with the step sky")
    if not work.view.perspective:
        raise ValueError("cloud: the sky shows only in views with perspective: look with stand and toward, or through the camera")
    if not isinstance(cast(object, kind), str) or kind.upper() not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {shown(kind)}")
    points = path_arg(path, "path", least=2)
    line = resampled(smoothed(points) if len(points) > 2 else points, 2.0)[0]
    length = float(np.linalg.norm(line[-1] - line[0]))
    if length < 8.0:
        raise ValueError("path: the foot of a cloud is a line from its one end to its other, at least 8 pixels long")
    if high is None:
        tops = np.full(3, 0.36 * length if kind.upper() == "BILLOW" else 0.12 * length)
    else:
        given = list(high) if isinstance(high, (list, tuple)) else [high, high]
        if not given:
            raise ValueError("high: give a number of pixels, or one for each part of the way")
        tops = np.array([number(value, "high", low=0.0, high=1e4) for value in given * (2 if len(given) == 1 else 1)])
    if float(tops.max()) < 2.0:
        raise ValueError("high: a cloud must be at least 2 pixels high")
    lit, dark = linear(check_colour(colour, "colour")), linear(check_colour(shade, "shade"))
    tall = float(tops.max())
    low, top_ = line.min(axis=0) - (0.12 * length + 4.0, 1.25 * tall + 4.0), line.max(axis=0) + (0.12 * length + 4.0, 0.2 * tall + 4.0)
    scale = min(2.0, _WIDEST / float((top_ - low).max()))
    size = np.maximum(np.ceil((top_ - low) * scale).astype(int), 4)
    noise = np.random.default_rng(whole(seed, "seed", low=0, high=10**6))
    foot = (line - low) * scale
    if kind.upper() == "BILLOW":
        cover, rgb = _billows(foot, np.interp(np.linspace(0.0, 1.0, len(line)), np.linspace(0.0, 1.0, len(tops)), tops) * scale,
                              (int(size[0]), int(size[1])), _sun(work), lit, dark, noise)
    else:
        cover, rgb = _wisps(foot, tall * scale, (int(size[0]), int(size[1])), noise), np.broadcast_to(lit, (int(size[1]), int(size[0]), 3))
    seen = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(np.maximum(rgb, 1e-9), 1.0 / 2.4) - 0.055).astype(np.float32)

    def layer(values: Any) -> Cover:
        return Cover(np.ascontiguousarray(values), float(low[0]), float(low[1]), scale)

    ink = _Painted(np.zeros(1), np.zeros((1, 3)), None, False, number(opacity, "opacity", low=0.0, high=1.0), "MIX", 0.0, 1.0, None, 0,
                   tuple(layer(seen[..., k]) for k in range(3)))
    work.marks.append(line)
    return on_sky(work, layer(cover), ink, radius=1.0)


def _sun(work: Work) -> Floats:
    """Where the light comes from as seen in the picture: right, up and towards the viewer. Never quite from behind the cloud."""
    toward = np.array(light_of(bpy.context.scene).toward, dtype=np.float64)
    seen = np.array(work.view.view_to_world, dtype=np.float64)[:3, :3].T @ (toward / np.linalg.norm(toward))
    seen[1], seen[2] = max(float(seen[1]), 0.35), max(float(seen[2]), 0.3)
    return seen / np.linalg.norm(seen)


def _eased(low: float, high: float, x: Any) -> Any:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _puffs(foot: Floats, tops: Floats, noise: np.random.Generator) -> Floats:
    """The billows of a cloud, those at the back first: across, down and radius of each, the same of the great one it grows
    on, and how far it is from that one (0: it is one)."""
    count, tall = len(foot), float(tops.max())
    share = np.linspace(0.0, 1.0, count)
    # Towers of different heights, none at the very ends.
    many = max(2, round(1.1 * float(np.linalg.norm(foot[-1] - foot[0])) / tall))
    middles = (np.arange(many) + 0.5 + 0.6 * (noise.random(many) - 0.5)) / many
    heights = 0.45 + 0.4 * noise.random(many)
    heights[int(noise.integers(many))] = 1.0
    towers = (heights[:, None] * np.exp(-0.5 * ((share - middles[:, None]) / (0.4 / many)) ** 2)).max(axis=0)
    height = tops * np.maximum(towers, 0.24) * np.minimum(1.0, 1.7 * np.sqrt(np.clip(np.minimum(share, 1.0 - share), 0.0, 1.0) + 0.003))
    out: list[tuple[float, ...]] = []

    def grow(x: float, y: float, r: float, front: float, great: tuple[float, float, float], left: int) -> None:
        out.append((x, y, r, *great, float(2 - left), front))
        if left == 0 or r < 0.075 * tall:
            return
        some = 7 if left == 2 else 4
        for turn in np.linspace(-0.04, 1.04, some) * math.pi + noise.normal(size=some) * 0.15:
            if noise.random() < 0.15:
                continue
            small = r * (0.34 + 0.3 * noise.random())
            away = r - (0.1 + 0.3 * noise.random()) * small
            grow(x + math.cos(turn) * away, y - math.sin(turn) * away, small, front + 0.1 * (noise.random() - 0.6), great, left - 1)

    at = 0.0
    step = max(float(np.linalg.norm(foot[1] - foot[0])), 1e-6)
    while at < count - 1:
        k = int(at)
        up = float(height[k])
        r = max(up * (0.34 + 0.14 * noise.random()), 0.13 * tall)
        y = 0.2 * r
        while True:
            size = r * (0.85 + 0.35 * noise.random())
            x, down = float(foot[k, 0]) + noise.normal() * 0.2 * r, float(foot[k, 1]) - y
            grow(x, down, size, 1.0 - y / max(tall, 1.0) + 0.25 * noise.random(), (x, down, size), 2)
            if y + r >= up:
                break
            y = min(y + 0.95 * r, max(up - r, y + 0.35 * r))
        at += max(0.95 * r / step, 1.0)
    return np.array(sorted(out, key=lambda entry: entry[-1]))


def _billows(foot: Floats, tops: Floats, size: tuple[int, int], sun: Floats, lit: Floats, dark: Floats, noise: np.random.Generator) -> tuple[Floats32, Floats32]:
    """How much of the sky a cloud covers, and its colour (linear), as pictures."""
    wide, high = size
    tall = float(tops.max())
    cover = np.zeros((high, wide), dtype=np.float32)
    light = np.zeros((high, wide), dtype=np.float32)  # 0 in shade, 1 where the sun is
    order = np.argsort(foot[:, 0])
    base = np.interp(np.arange(wide), foot[order, 0], foot[order, 1])
    middle_x, half = float(foot[:, 0].mean()), 0.5 * float(np.ptp(foot[:, 0])) + 1e-6
    for x, y, r, great_x, great_y, great_r, away, _front in _puffs(foot, tops, noise):
        reach = 1.12 * r + 1.0
        c0, c1, r0, r1 = max(int(x - reach), 0), min(int(x + reach) + 2, wide), max(int(y - reach), 0), min(int(y + reach) + 2, high)
        if c1 <= c0 or r1 <= r0:
            continue
        across, down = np.meshgrid(np.arange(c0, c1, dtype=np.float32), np.arange(r0, r1, dtype=np.float32))
        dx, dy = across - np.float32(x), np.float32(y) - down
        far = np.sqrt(dx * dx + dy * dy)
        turn = np.arctan2(dy, dx)
        first, second = noise.random(2) * 6.3
        edge = np.float32(r) * (1.0 + 0.05 * np.sin(3.0 * turn + first) + 0.03 * np.sin(7.0 * turn + second))

        def faced(dx: Any, dy: Any, radius: Any) -> Any:
            nx, ny = dx / radius, dy / radius
            return nx * sun[0] + ny * sun[1] + np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0)) * sun[2]

        # Two edges, as painted: a clear one where light ends, a soft one within the light. A small billow has most of its
        # light from the great one it grows on, so that the forms stay large.
        own, great = faced(dx, dy, edge), faced(across - np.float32(great_x), np.float32(great_y) - down, 1.35 * great_r)
        mine = 0.55 * _eased(0.2, 0.36, own) + 0.45 * _eased(0.0, 0.9, own)
        theirs = _eased(0.05, 0.75, great)
        share = (1.0, 0.5, 0.4)[int(away)]
        mine = share * mine + (1.0 - share) * theirs
        raised = np.clip((np.interp(x, np.arange(wide), base) - y) / tall, 0.0, 1.0)
        aside = np.clip((x - middle_x) / half * np.sign(sun[0]), -1.0, 1.0) * min(abs(float(sun[0])), 0.6)
        mine = mine * np.clip(0.5 + 0.55 * raised ** 0.6 + 0.3 * aside, 0.0, 1.0)
        # Its rim is clear above, and its foot goes over into what is before it.
        laid = _eased(0.0, 0.05 + 0.1 * away, 1.0 - far / edge) * _eased(-0.9, 0.35, dy / edge)
        light[r0:r1, c0:c1] += (laid * (mine - light[r0:r1, c0:c1])).astype(np.float32)
        cover[r0:r1, c0:c1] = np.maximum(cover[r0:r1, c0:c1], np.clip(edge - far + 0.5, 0.0, 1.0))
    rows = np.arange(high)[:, None]
    wave = noise_at(np.column_stack([np.arange(wide) / (0.3 * tall), np.zeros(wide), np.zeros(wide)]), int(noise.integers(1000)))[None] - 0.5
    over = (base[None] + 0.22 * tall * wave - rows) / tall  # how high above the foot, in heights of the cloud
    cover = cover * _eased(-0.08, 0.16, over)
    # Towards the foot it takes on the colour of the air behind it.
    pale = np.minimum(dark * np.array((1.12, 1.08, 1.02)), 1.0)
    under = pale + _eased(0.05, 0.45, over)[..., None] * (dark - pale)
    share = np.clip(light, 0.0, 1.0)[..., None]
    middle = 0.4 * dark + 0.6 * lit
    colour = np.where(share < 0.5, under + 2.0 * share * (middle - under), middle + (2.0 * share - 1.0) * (lit - middle))
    return cover.astype(np.float32), colour.astype(np.float32)


def _wisps(foot: Floats, tall: float, size: tuple[int, int], noise: np.random.Generator) -> Floats32:
    """Thin high cloud, drawn out along a line."""
    wide, high = size
    x, y = np.arange(wide), np.arange(high)[:, None]
    order = np.argsort(foot[:, 0])
    base = np.interp(x, foot[order, 0], foot[order, 1])
    length = float(np.ptp(foot[:, 0])) + 1e-6
    along = (x - float(foot[:, 0].min())) / length
    up = (base - y) / tall
    lean = np.broadcast_to(along[None] * 6.0 + 0.9 * up, (high, wide))
    chance = int(noise.integers(1000))
    spots = np.stack([lean * 0.9, up * 3.4 + 0.8 * np.sin(3.0 * along + chance)[None], np.zeros((high, wide))], axis=-1).reshape(-1, 3)
    threads = 0.65 * noise_at(spots * (1.0, 2.6, 1.0), chance) + 0.35 * noise_at(spots * (2.0, 7.0, 1.0), chance + 9)
    body = np.exp(-0.5 * ((up - 0.45) / 0.26) ** 2) * _eased(-0.05, 0.3, along)[None] * _eased(1.05, 0.55, along)[None]
    return (np.clip(_eased(0.36, 0.78, threads.reshape(high, wide)) * body * 1.25, 0.0, 0.92)).astype(np.float32)
