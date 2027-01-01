# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that paints a cloud on the sky, as background painters build one: billows on billows, those
behind first, each lit from where the scene's light stands and going over into shade below, on a flat foot that fades. Or a
long torn bank along a line, as wind draws it over a whole sky: its edges bright where they face the sun, its body in shade.
Or one with a body, through which the light is followed (``_agent.cloud_light``): lumps on lumps, scraps about it, bright on the
side of the sun alone. The farther the light has come through it the redder it is, and what it does not reach takes on the tone of
the sky behind it and melts into that below.
"""

from __future__ import annotations

__all__ = ("cloud",)

import math
from dataclasses import dataclass, field
from typing import Any, cast, override

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .._links import components
from .._numbers import number, shown, whole
from ._eyes import place_at
from ._paint import Cover, Ink, noise_at, on_sky
from ._picture import blurred
from ._sky import clouds_apart, painted_sky
from ._sun import light_of
from ._work import Work, check_colour, linear, path_arg, resampled, smoothed

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]

KINDS = ("CUMULUS", "BILLOW", "WISP", "SWEEP")
_BANDS = ("CUMULUS", "SWEEP")  # those that have a width along their line
_PLANES = 0.2  # how much of a cloud's light is drawn together into planes: more, and it is cut out of paper
_BRIGHT = 0.75  # of a cloud's light, where its lit side begins
_ALONE = 0.4  # of a cloud's light: a patch of more than that which lies all in its shade is a stain
_FADED = 0.06  # so far down it is dimmed,
_LEFT = 0.12  # and this much is left of what it has above that
_BEHIND = -0.22  # how far behind the clouds the sun stands at most, or one saw no form in their shade
_WIDEST = 2600  # pixels of the picture a cloud is painted in, before it goes on the sky


@dataclass(eq=False)
class _Painted(Ink):
    """Paint whose colour is another at every place: a picture of its own over the view."""

    layers: tuple[Cover, ...] = field(default=())

    @override
    def colour(self, spots: Floats) -> Floats:
        return np.column_stack([layer.at(spots) for layer in self.layers])


def cloud(work: Work, *, path: object, high: object = None, kind: str = "BILLOW", colour: object = "#fffdf8", shade: object = "#a7bfe8",
          width: object = None, much: float | None = None, lump: float | None = None, crisp: float | None = None,
          melt: float | None = None, opacity: float = 1.0,
          seed: int = 0) -> dict[str, Any]:
    """Paint a cloud on the sky that stands on a line, or is drawn out along it."""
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
    of_kind = kind.upper()
    if of_kind in _BANDS and high is not None:
        raise ValueError(f"high: a {of_kind} is as wide as its 'width', one number or several along its path")
    if of_kind not in _BANDS and (width is not None or much is not None):
        raise ValueError(f"{'width' if width is not None else 'much'} is for the kinds {' and '.join(_BANDS)}; a {of_kind} is as 'high' as you say")
    for name, value in (("lump", lump), ("crisp", crisp), ("melt", melt)):
        if value is not None and of_kind != "CUMULUS":
            raise ValueError(f"{name} is for the kind CUMULUS")
    lit, dark = linear(check_colour(colour, "colour")), linear(check_colour(shade, "shade"))
    noise = np.random.default_rng(whole(seed, "seed", low=0, high=10**6))
    if of_kind in _BANDS:
        wides = [0.3 * length] if width is None else list(width) if isinstance(width, (list, tuple)) else [width]
        if not wides:
            raise ValueError("width: give a number of pixels, or one for each part of the way")
        breadth = np.array([number(value, "width", low=2.0, high=1e4) for value in wides * (2 if len(wides) == 1 else 1)])
        if of_kind == "CUMULUS":
            low, scale, cover, rgb = _cumulus(work, line, breadth, lit, dark, much=0.6 if much is None else number(much, "much", low=0.0, high=1.0),
                                              lump=0.35 if lump is None else number(lump, "lump", low=0.05, high=1.0),
                                              crisp=0.7 if crisp is None else number(crisp, "crisp", low=0.0, high=1.0),
                                              melt=0.4 if melt is None else number(melt, "melt", low=0.0, high=1.0), seed=int(noise.integers(2**20)))
            return _laid(work, line, low, scale, cover, rgb, opacity)
        low, scale, cover, rgb = _sweep(work, line, breadth, 0.55 if much is None else number(much, "much", low=0.0, high=1.0), lit, dark, noise)
        return _laid(work, line, low, scale, cover, rgb, opacity)
    if high is None:
        tops = np.full(3, 0.36 * length if of_kind == "BILLOW" else 0.12 * length)
    else:
        given = list(high) if isinstance(high, (list, tuple)) else [high, high]
        if not given:
            raise ValueError("high: give a number of pixels, or one for each part of the way")
        tops = np.array([number(value, "high", low=0.0, high=1e4) for value in given * (2 if len(given) == 1 else 1)])
    if float(tops.max()) < 2.0:
        raise ValueError("high: a cloud must be at least 2 pixels high")
    tall = float(tops.max())
    low, top_ = line.min(axis=0) - (0.12 * length + 4.0, 1.25 * tall + 4.0), line.max(axis=0) + (0.12 * length + 4.0, 0.2 * tall + 4.0)
    scale = min(2.0, _WIDEST / float((top_ - low).max()))
    size = np.maximum(np.ceil((top_ - low) * scale).astype(int), 4)
    foot = (line - low) * scale
    if of_kind == "BILLOW":
        cover, rgb = _billows(foot, np.interp(np.linspace(0.0, 1.0, len(line)), np.linspace(0.0, 1.0, len(tops)), tops) * scale,
                              (int(size[0]), int(size[1])), _sun(work), lit, dark, noise)
    else:
        cover, rgb = _wisps(foot, tall * scale, (int(size[0]), int(size[1])), noise), np.broadcast_to(lit, (int(size[1]), int(size[0]), 3))
    return _laid(work, line, low, scale, cover, rgb, opacity)


def _laid(work: Work, line: Floats, low: Floats, scale: float, cover: Any, rgb: Any, opacity: float) -> dict[str, Any]:
    """Lay a cloud's picture, its colours in linear light, on the sky: ``low`` is the pixel its corner lies at, ``scale`` its texels a pixel."""
    seen = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(np.maximum(rgb, 1e-9), 1.0 / 2.4) - 0.055).astype(np.float32)

    def layer(values: Any) -> Cover:
        return Cover(np.ascontiguousarray(values), float(low[0]), float(low[1]), scale)

    ink = _Painted(np.zeros(1), np.zeros((1, 3)), None, False, number(opacity, "opacity", low=0.0, high=1.0), "MIX", 0.0, 1.0, None, 0,
                   tuple(layer(seen[..., k]) for k in range(3)))
    work.marks.append(line)
    return on_sky(work, layer(cover), ink, radius=1.0, apart=clouds_apart())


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


def _between(coarse: Floats, each: int, size: tuple[int, int]) -> Floats32:
    """A coarse picture, a value every so many texels from the first on, at every texel."""
    c, r = np.arange(size[0]) / each, np.arange(size[1]) / each
    c0, r0 = np.minimum(c.astype(int), coarse.shape[1] - 2), np.minimum(r.astype(int), coarse.shape[0] - 2)
    fc, fr = (c - c0)[None], (r - r0)[:, None]
    above = (1.0 - fc) * coarse[r0][:, c0] + fc * coarse[r0][:, c0 + 1]
    below = (1.0 - fc) * coarse[r0 + 1][:, c0] + fc * coarse[r0 + 1][:, c0 + 1]
    return ((1.0 - fr) * above + fr * below).astype(np.float32)


def _sweep(work: Work, line: Floats, breadth: Floats, much: float, lit: Floats, dark: Floats,
           noise: np.random.Generator) -> tuple[Floats, float, Floats32, Floats]:
    """A torn bank along a line. What it is made of is as large as the bank is wide there, so that it runs into the distance where
    that gets narrow."""
    wide = np.interp(np.linspace(0.0, 1.0, len(line)), np.linspace(0.0, 1.0, len(breadth)), breadth)
    low, top_ = (line - 0.75 * wide[:, None]).min(axis=0), (line + 0.75 * wide[:, None]).max(axis=0)
    scale = min(2.0, _WIDEST / float((top_ - low).max()))
    size = (max(int((top_[0] - low[0]) * scale), 8), max(int((top_[1] - low[1]) * scale), 8))
    # Along the bank and across it, in widths of it: on a coarse net, for they change slowly.
    each = max(4, round(max(size) / 220))
    x, y = np.meshgrid(np.arange(0, size[0] + each, each), np.arange(0, size[1] + each, each))
    spots = np.column_stack([x.ravel(), y.ravel()]) / scale + low
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(2.0 * steps / (wide[1:] + wide[:-1]))])
    thin = np.linspace(0, len(line) - 1, min(len(line), 160)).astype(int)
    gaps = spots[:, None] - line[thin][None]
    # The nearest places of the line count together, or a bend in it would crease the cloud.
    share = np.square(gaps).sum(axis=2) / np.square(wide[thin])[None]
    share = np.exp(-(share - share.min(axis=1, keepdims=True)) / 0.004)
    share /= share.sum(axis=1, keepdims=True)
    ways = np.gradient(line, axis=0)
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    ahead, beside = (gaps * ways[thin][None]).sum(axis=2), gaps[..., 0] * -ways[thin, 1] + gaps[..., 1] * ways[thin, 0]
    u = _between((share * (along[thin][None] + ahead / wide[thin][None])).sum(axis=1).reshape(x.shape), each, size)
    v = _between((share * beside / wide[thin][None]).sum(axis=1).reshape(x.shape), each, size)
    span = float(along[-1])
    chance = int(noise.integers(10**5))

    def layer(across: float, over: float, seed: int, bend: Any = 0.0) -> Floats32:
        return noise_at(np.column_stack([(u * across + bend).ravel(), (v * over + bend).ravel(), np.zeros(u.size)]), chance + seed).reshape(u.shape).astype(np.float32)

    bend = 1.2 * (layer(0.8, 1.2, 1) - 0.5)
    # Long in the large, round in the small: heaps on a stream.
    large = 0.62 * layer(0.8, 1.9, 2, bend) + 0.38 * layer(2.2, 3.6, 3, 1.4 * bend)
    heaps = np.abs(2.0 * layer(4.6, 6.0, 4, 1.8 * bend) - 1.0)  # round tops with creases between them, as billows have
    small = np.abs(2.0 * layer(10.0, 12.5, 5, 2.6 * bend) - 1.0)
    hair = layer(0.9, 13.0, 6, 2.0 * bend)  # threads the wind draws out of it
    room = np.clip(1.0 - np.square(2.0 * v / 1.25), 0.0, 1.0) * _eased(-0.25, 0.55, u) * _eased(span + 0.25, span - 0.55, u)
    edge = 0.66 - 0.36 * much
    body = large + 0.34 * (room - 0.72) - edge
    over = np.where(room <= 0.0, -1.0, body - 0.085 * heaps - 0.035 * small + 0.04)
    # Clear where it is heaped, and frayed where the wind takes it.
    frayed = 0.03 + 0.11 * _eased(0.42, 0.62, layer(1.7, 2.6, 7, bend))
    cover = _eased(-0.2 * frayed, 0.8 * frayed, over)
    cover = np.maximum(cover, 0.4 * _eased(-0.14, 0.03, over) * _eased(0.45, 0.8, hair)) * _eased(0.0, 0.2, room)
    # Light goes some way into it: what counts is how much of it lies between a place and the sun.
    local = _between((share * wide[thin][None]).sum(axis=1).reshape(x.shape), each, size) * scale
    toward = np.array(light_of(bpy.context.scene).toward, dtype=np.float64)
    spot, deep = work.view.project((work.view.eye + toward / np.linalg.norm(toward) * 1000.0)[None])
    columns, rows = np.arange(size[0], dtype=np.float32)[None], np.arange(size[1], dtype=np.float32)[:, None]
    if deep[0] > 0.0:  # it stands behind the clouds: they are lit from its place in the picture
        to_x, to_y = float((spot[0, 0] - low[0]) * scale) - columns, float((spot[0, 1] - low[1]) * scale) - rows
        away = np.hypot(to_x, to_y)
        to_x, to_y = to_x / np.maximum(away, 1.0), to_y / np.maximum(away, 1.0)
        near = np.exp(-away / (0.45 * scale * work.view.width))
        # Overhead they are seen from below, and lit from above.
        to_y = to_y - 0.35
    else:
        sun = _sun(work)
        to_x, to_y, near = np.full((1, 1), float(sun[0])), np.full((1, 1), -float(sun[1])), np.full((1, 1), 0.5)

    def towards(values: Floats32, off: float) -> Floats32:
        """What lies so many widths of the bank nearer to the sun."""
        c = np.clip(columns + off * local * to_x, 0, size[0] - 1).astype(np.int64)
        r = np.clip(rows + off * local * to_y, 0, size[1] - 1).astype(np.int64)
        return values[r, c]

    thick = (np.clip(over + 0.02, 0.0, 0.24) * 4.2).astype(np.float32)
    before = 0.2 * thick
    for off, weight in ((0.02, 0.2), (0.05, 0.35), (0.1, 0.5), (0.17, 0.5), (0.27, 0.4), (0.4, 0.3)):
        before += weight * towards(thick, off)
    # The heaps on it have a side to the sun too, in three sizes: one sees its form within the shade.
    round_ = ((1.0 - heaps) + 0.35 * (1.0 - small)).astype(np.float32)
    broad = large.astype(np.float32)
    raised = 0.42 * (round_ - towards(round_, 0.05)) + 3.2 * (broad - towards(broad, 0.12)) + 0.9 * (thick - towards(thick, 0.09))
    formed = 0.5 + 0.5 * np.tanh(1.3 * raised)
    through = np.exp(-1.05 * before)
    deep_ = _eased(0.0, 0.35, thick)  # where it is thin there is no form to see, only light
    light = through * (0.8 + 0.2 * formed) + (0.42 * formed + 0.10 * near) * (1.0 - through) * deep_
    tone = 0.25 * _eased(0.36, 0.62, light) + 0.75 * np.clip(1.05 * light, 0.0, 1.0)
    tone = np.clip(tone * (0.76 + 0.44 * near), 0.0, 1.0)[..., None].astype(np.float32)
    # The sun shines through it close by: there its shade is warm, and coolest far off.
    dark = dark * (0.9, 0.94, 1.0) + 0.45 * np.asarray(near, dtype=np.float32)[..., None] * (0.55 * lit + 0.45 * dark - dark * (0.9, 0.94, 1.0))
    middle = 0.5 * dark + 0.5 * lit * (1.0, 0.95, 0.93)
    rgb = np.where(tone < 0.5, dark + 2.0 * tone * (middle - dark), middle + (2.0 * tone - 1.0) * (lit - middle))
    return low, scale, cover.astype(np.float32), rgb


def _islands(tone: Floats32, cover: Floats32, each: int, size: tuple[int, int]) -> Floats32:
    """Where a patch of light lies all in the shade of a cloud, 0 to 1 at every texel: light begins at an edge, and alone in there it is a stain."""
    small = [blurred(value, each // 2)[::each, ::each] for value in (tone, cover)]
    there = np.pad(small[1] > 0.5, 1)
    lit = np.pad(small[0] > _ALONE, 1) & there
    out = np.zeros((size[1] // each + 2, size[0] // each + 2))
    if not lit.any():
        return _between(out, each, size)
    index = np.full(lit.shape, -1, dtype=np.int64)
    index[lit] = np.arange(np.count_nonzero(lit))
    pairs = [np.column_stack([a[both], b[both]]) for a, b in ((index[1:], index[:-1]), (index[:, 1:], index[:, :-1])) for both in [(a >= 0) & (b >= 0)]]
    label = components(int(index.max()) + 1, np.concatenate(pairs))
    border, open_ = np.zeros(lit.shape, dtype=np.bool_), np.zeros(lit.shape, dtype=np.bool_)
    for axis in (0, 1):
        for step in (-1, 1):
            border |= ~np.roll(lit, step, axis)
            open_ |= ~np.roll(there, step, axis)
    around, free = (np.bincount(label, (found & lit)[lit], len(label)) for found in (border, open_))
    whose = np.zeros(lit.shape, dtype=np.int8)  # 1 is such a patch's, 2 is of the light that comes in from an edge
    whose[lit] = np.where(free < 0.06 * np.maximum(around, 1.0), 1, 2)[label]
    dim = np.pad(small[0] > _FADED, 1) & there
    for _ring in range(max(lit.shape) // 8):  # each with the half-light round it, up to where they meet
        beside = [np.roll(whose, step, axis) for axis in (0, 1) for step in (-1, 1)]
        new = dim & (whose == 0)
        grown = np.where(new, np.maximum.reduce(beside), whose)
        if np.array_equal(grown, whose):
            break
        whose = grown
    alone = blurred(blurred((whose == 1).astype(np.float32), 2), 2)[1:-1, 1:-1]
    out[:alone.shape[0], :alone.shape[1]] = alone
    return _between(out, each, size)


def _cumulus(work: Work, line: Floats, breadth: Floats, lit: Floats, dark: Floats, *, much: float, lump: float, crisp: float,
             melt: float, seed: int) -> tuple[Floats, float, Floats32, Floats32]:
    """A cloud with a body along a line, as thick as it is wide there, and the light that finds its way through."""
    half = 0.5 * np.interp(np.linspace(0.0, 1.0, len(line)), np.linspace(0.0, 1.0, len(breadth)), breadth)
    # What lies beyond the picture counts too: the light comes from there.
    low, top_ = (line - 1.5 * half[:, None]).min(axis=0), (line + 1.5 * half[:, None]).max(axis=0)
    sky = painted_sky()
    assert sky is not None
    fine = 1.15 * int(sky.size[0]) / math.pi * work.view.pixel_size(1.0)  # no finer than the sky can hold
    scale = min(2.0, fine, _WIDEST / float((top_ - low).max()))
    size = (max(int((top_[0] - low[0]) * scale), 8), max(int((top_[1] - low[1]) * scale), 8))
    each = max(4, round(max(size) / 340))
    x, y = np.meshgrid(np.arange(size[0] // each + 2) * each, np.arange(size[1] // each + 2) * each)
    spots = np.column_stack([x.ravel(), y.ravel()]) / scale + low
    # How far along and beside the line, in half widths of it: lumps are small where it is narrow.
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(2.0 * steps / (half[1:] + half[:-1]))])
    ways = np.gradient(line, axis=0)
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    down = np.where(ways[:, 0] < 0.0, -1.0, 1.0)
    thin = np.linspace(0, len(line) - 1, min(len(line), 200)).astype(int)
    places = np.empty((len(spots), 3))
    for start in range(0, len(spots), 16384):
        gaps = spots[start:start + 16384, None] - line[thin][None]
        # The nearest places of the line count together, or a bend in it would crease the cloud.
        share = np.square(gaps).sum(axis=2) / (0.005 * float(np.mean(half)) ** 2)
        share = np.exp(share.min(axis=1, keepdims=True) - share)
        share /= share.sum(axis=1, keepdims=True)
        ahead = (gaps * ways[thin][None]).sum(axis=2)
        beside = (gaps[..., 1] * ways[thin, 0] - gaps[..., 0] * ways[thin, 1]) * down[thin]
        places[start:start + 16384] = np.column_stack([(share * (along[thin] + ahead / half[thin])).sum(axis=1),
                                                       (share * beside / half[thin]).sum(axis=1), (share * half[thin]).sum(axis=1) * scale])
    # The way to the sun at each place of the sky: right, up and towards the viewer. It never stands wholly behind the cloud, or one saw
    # nothing of its forms.
    light = light_of(bpy.context.scene)
    toward = np.array(light.toward, dtype=np.float64)
    toward /= np.linalg.norm(toward)
    ahead_ = place_at(work.view, spots, 1.0) - work.view.eye
    ahead_ /= np.linalg.norm(ahead_, axis=1)[:, None]
    right = np.cross(ahead_, (0.0, 0.0, 1.0))
    right /= np.maximum(np.linalg.norm(right, axis=1), 1e-6)[:, None]
    suns = np.column_stack([right @ toward, np.cross(right, ahead_) @ toward + 0.2, np.maximum(-(ahead_ @ toward), _BEHIND)])
    suns /= np.linalg.norm(suns, axis=1)[:, None]
    told = np.frombuffer(_agent.cloud_light(size[0], size[1], each, places.astype(np.float32), suns.astype(np.float32), span=float(along[-1]),
                                            size=0.5 / lump, much=much, crisp=crisp, seed=seed), dtype=np.float32).reshape(size[1], size[0], 3)
    cover, sunny, open_ = told[..., 0], told[..., 1], told[..., 2:]
    # Close to the sun all of it glows.
    off = np.degrees(np.arccos(np.clip(ahead_ @ toward, -1.0, 1.0))).reshape(x.shape)
    glow = _between(np.exp(-off / 18.0), each, size)[..., None]
    tone = (np.clip((sunny - 0.05) / 0.53, 0.0, 1.25)[..., None] * (0.86 + 0.3 * glow)).astype(np.float32)
    # A painter's clouds have planes: some of each tone lies close to one of three.
    planes = np.interp(tone, (0.0, 0.16, 0.34, 0.60, 0.80, 1.16), (0.0, 0.04, 0.36, 0.52, 0.86, 1.10)).astype(np.float32)
    tone = (1.0 - _PLANES) * tone + _PLANES * planes
    # Half-tones are few: many, and a cloud before a low sun is brown.
    tone = np.where(tone < _BRIGHT, 0.5 * (tone + _BRIGHT * _eased(0.1, _BRIGHT, tone)), tone).astype(np.float32)
    stain = _islands(tone[..., 0], cover, each, size)[..., None]
    tone += stain * (np.minimum(tone, _FADED + _LEFT * (tone - _FADED)) - tone)
    sun = linear(np.array(light.sun, dtype=np.float64))
    shade = dark * (0.80 + 0.40 * open_)
    shade = shade + 0.45 * glow * (0.5 * sun - shade)
    bright = lit * (1.0 + 0.25 * glow)
    # Of a warm light less and less is left the farther it has come through, its blue first: gold, orange, rose, and then the shade.
    warm = float(np.clip(1.0 - lit[2] / max(float(lit[0]), 1e-6), 0.0, 1.0))
    left = np.clip(tone, 0.0, 1.0)
    rgb = shade * (1.0 - left) + bright * np.power(left, np.array((1.0 - 0.2 * warm, 1.0 + 0.55 * warm, 1.0 + 0.7 * warm)))
    hottest = (lit + 0.45 * (np.array((1.0, 1.0 - 0.05 * warm, 1.0 - 0.28 * warm)) - lit)) * (1.0 + 0.3 * glow)
    rgb = rgb + np.clip((tone - 0.80) / 0.34, 0.0, 1.0) * (hottest - bright)
    # What is in shade melts into the sky, its foot most of all.
    dull = 1.0 - _eased(0.0, 0.5, tone[..., 0])
    foot = _eased(-0.3, 0.75, _between(places[:, 1].reshape(x.shape), each, size))
    cover = np.power(_eased(0.0, 1.0, cover), 1.0 + 0.8 * dull) * (1.0 - np.minimum(melt * dull * (0.75 + 0.75 * foot), 1.0))
    return low, scale, cover.astype(np.float32), np.clip(rgb, 0.0, 1.0).astype(np.float32)
