# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownArgumentType=false

"""
What can be measured of a picture's composition, for ``agent.composition``: numbers only, no scene.

A picture is its colours, how far away what it shows is, and which object is at each pixel. ``measure`` reads
from them what a person looks for with half-closed eyes: where the lights and darks lie, what draws the eye, whether
near things stand out from what is behind them. ``judge`` says what is wrong in words. The limits were set on
pictures of landscapes, towns and rooms, as they were and spoiled on purpose; they find faults, not beauty.
"""

from __future__ import annotations

__all__ = ("FAULTS", "Fault", "Picture", "blur", "drawing", "judge", "measure", "oklab", "score", "smaller")

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int32]
Bools = npt.NDArray[np.bool_]

_TO_LMS = np.array(((0.4122214708, 0.5363325363, 0.0514459929), (0.2119034982, 0.6806995451, 0.1073969566),
                    (0.0883024619, 0.2817188376, 0.6299787005)))
_TO_LAB = np.array(((0.2104542553, 0.7936177850, -0.0040720468), (1.9779984951, -2.4285922050, 0.4505937099),
                    (0.0259040371, 0.4072265900, -0.4331306490)))
#: The longer side of the picture that is measured, pixels: details smaller than a hundredth do not count.
ACROSS = 192


@dataclass(eq=False)
class Picture:
    """What a camera shows, the top row first."""

    #: The colours as they are on the screen, 0 to 1, H x W x 3.
    rgb: Floats
    #: Metres to what is at each pixel, infinite for the sky.
    depth: Floats
    #: Which object is at each pixel, -1 for none.
    owner: Ints
    #: How steeply each pixel looks up: the height of its ray's end, a metre away.
    rise: Floats
    #: Degrees the camera is tipped to the side, clockwise.
    roll: float = 0.0
    #: Where the subject is, if there is one.
    subject: Bools | None = None
    #: How large the subject would be with nothing in front of it, a share of the picture.
    whole: float | None = None
    #: An inside: there is no skyline and no edge of the land.
    indoors: bool = False
    #: The depths are not those of what shows: one looks through a wall that is only seen from its other side.
    through: bool = False
    #: Nothing shows but the subject and a backdrop: a picture of one thing, not of a place.
    alone: bool = False


@dataclass(frozen=True)
class Fault:
    """
    One thing that is wrong with a picture.

    :ivar kind: A name in ``FAULTS``.
    :ivar says: What is wrong, in this picture.
    :ivar at: Where: left, top, right and bottom, 0 to 1 from the top left; None for all of it.
    :ivar points: How much it takes from the score.
    """

    kind: str
    says: str
    at: tuple[float, float, float, float] | None
    points: float


#: What is looked for: what it is called, and what helps.
FAULTS: dict[str, tuple[str, str]] = {
    "TILTED": ("The horizon is tilted", "Level the camera, or tip it far enough to look meant"),
    "HALVED": (
        "The picture is cut in half",
        "Point the camera a little higher or lower, so that a third is on one side"),
    "WORLDS_EDGE": (
        "The end of the ground shows",
        "Look less far down, go lower, or let hills, trees or haze hide the edge"),
    "BARE": ("There is next to nothing to see", "Turn towards something, or go nearer"),
    "BLOCKED": ("Something close stands in the view", "Go past it, or move it aside"),
    "MELTING": (
        "Things melt into what is behind them",
        "Move the sun to the side, or put haze or a lighter ground behind them"),
    "BURNT": ("It is too bright to see much", "Lower the exposure or the light"),
    "DARK": ("It is too dark to see much", "Raise the exposure or the light"),
    "PALE": (
        "There are no lights and darks",
        "Use one strong light from the side, and less light from all round or less haze"),
    "SCATTERED": ("Nothing draws the eye", "Give one thing more light, a colour of its own or room around it"),
    "DRAWN_OUT": (
        "The eye is drawn out of the picture",
        "Turn the camera towards what draws it, or keep it out of the picture"),
    "BANDS": (
        "It lies in even bands from side to side",
        ("Let one thing stand out, such as a tall tree, a landmark or a gap, or go where a shore, a path or a "
         "ridge leads into it")),
    "EMPTY_FRONT": (
        "The near ground is empty",
        "Set something near: a stone, a plant, a path that leads in; or point the camera higher"),
    "LOPSIDED": (
        "All the weight is on one side",
        "Turn the camera towards it, or set something against it on the other side"),
    "HIDDEN": ("The subject is hidden", "Go where nothing stands in front of it"),
    "SMALL": ("The subject is lost in the distance", "Go nearer or use a longer lens"),
    "FILLED": ("The subject fills the picture", "Step back or use a wider lens"),
    "CUT": ("The subject is cut off", "Turn the camera towards it, or step back"),
    "AT_EDGE": ("The subject is at the edge", "Turn the camera towards it"),
    "FAINT": (
        "The subject hardly stands out",
        "Put it before the sky or a lighter ground, or light it from another side"),
    "TOUCHING": (
        "The subject just touches a line behind it",
        "Go a little higher, lower or aside, so that it crosses the line or stays clear"),
    "OUTSHONE": (
        "Something else draws the eye",
        "Dim it, take its colour back or move it, or light the subject more"),
}


def oklab(rgb: npt.NDArray[Any]) -> Floats:
    """Colours as people tell them apart: how light (0 to 1), green to red, blue to yellow."""
    given = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(given <= 0.04045, given / 12.92, ((given + 0.055) / 1.055) ** 2.4)
    return np.asarray(np.cbrt(linear @ _TO_LMS.T) @ _TO_LAB.T)


def blur(values: Floats, wide: float) -> Floats:
    """A picture blurred by a bell of ``wide`` pixels; its edges go on beyond it."""
    reach = max(1, math.ceil(2.5 * wide))
    bell = np.exp(-0.5 * (np.arange(-reach, reach + 1) / wide) ** 2)
    bell /= bell.sum()
    found = values
    for axis in (0, 1):
        pad = [(0, 0)] * found.ndim
        pad[axis] = (reach, reach)
        padded = np.pad(found, pad, mode="edge")
        length = found.shape[axis]
        total = np.zeros_like(found)
        for k, weight in enumerate(bell.tolist()):
            total += weight * (padded[k:k + length] if axis == 0 else padded[:, k:k + length])
        found = total
    return found


def smaller(picture: Picture, across: int = ACROSS) -> Picture:
    """A picture with a longer side of about ``across`` pixels: colours are averaged, the rest is as at every few."""
    height, width = picture.depth.shape
    step = max(1, max(height, width) // across)
    if step == 1:
        return picture
    rows, columns = height // step, width // step
    rgb = picture.rgb[:rows * step, :columns * step].reshape(rows, step, columns, step, 3).mean(axis=(1, 3))

    def thin(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return values[step // 2::step, step // 2::step][:rows, :columns]

    return Picture(rgb, thin(picture.depth), thin(picture.owner), thin(picture.rise), picture.roll,
                   None if picture.subject is None else thin(picture.subject), picture.whole, picture.indoors,
                   picture.through, picture.alone)


def drawing(lab: Floats) -> Floats:
    """
    How much each place draws the eye: how unlike what is round it, in light and in colour, it is at several sizes.
    1 is the most there is in the picture.
    """
    across = max(lab.shape[:2])
    parts = lab * np.array((1.0, 2.2, 2.2))
    total = np.zeros(lab.shape[:2])
    for size in (0.008, 0.018, 0.04):
        off = blur(parts, size * across) - blur(parts, 4.0 * size * across)
        total += np.sqrt((off ** 2).sum(axis=-1))
    total = blur(total, 0.02 * across)
    return np.asarray(total / max(float(total.max()), 1e-6))


def _box(where: Bools) -> tuple[float, float, float, float]:
    """Where some pixels are: left, top, right, bottom, 0 to 1."""
    rows, columns = np.flatnonzero(where.any(axis=1)), np.flatnonzero(where.any(axis=0))
    height, width = where.shape
    return (float(columns[0] / width), float(rows[0] / height), float((columns[-1] + 1) / width),
            float((rows[-1] + 1) / height))


def _around(where: Bools, reach: int) -> Bools:
    """Pixels and those within ``reach`` of them, up, down and to the sides."""
    found = where.copy()
    for _ in range(reach):
        grown = found.copy()
        grown[1:] |= found[:-1]
        grown[:-1] |= found[1:]
        grown[:, 1:] |= found[:, :-1]
        grown[:, :-1] |= found[:, 1:]
        found = grown
    return found


def _steps(picture: Picture, lab: Floats) -> Floats:
    """How unlike in colour the two sides are wherever something stands before something much farther."""
    found: list[Floats] = []
    depth = np.where(np.isfinite(picture.depth), picture.depth, 1e7)
    with np.errstate(divide="ignore"):
        far = np.log2(np.maximum(depth, 1e-4))
    for axis in (0, 1):
        if lab.shape[axis] < 8:
            continue
        rest = (slice(None),) * axis
        ahead, back = (*rest, slice(4, None)), (*rest, slice(None, -4))
        jump = np.abs(far[ahead] - far[back]) > 0.8
        found.append(np.linalg.norm(lab[ahead] - lab[back], axis=-1)[jump])
    return np.concatenate(found) if found else np.zeros(0)


def _division(lab: Floats) -> tuple[float, float, float]:
    """The line that parts a picture in an upper and a lower half: how far down it is, how strong, and how straight
    across."""
    height = lab.shape[0]
    band = max(2, round(0.06 * height))
    rows = lab.mean(axis=1)
    total = np.concatenate([np.zeros((1, 3)), np.cumsum(rows, axis=0)])
    at = np.arange(band, height - band + 1, dtype=np.int64)
    jump = np.linalg.norm((total[at + band] - total[at]) - (total[at] - total[at - band]), axis=1) / band
    best = int(at[int(np.argmax(jump))])
    # How many columns change there in the same way.
    above, below = lab[best - band:best].mean(axis=0), lab[best:best + band].mean(axis=0)
    way = rows[best:best + band].mean(axis=0) - rows[best - band:best].mean(axis=0)
    length = float(np.linalg.norm(way))
    along = ((below - above) @ way) / max(length ** 2, 1e-12)
    return best / height, float(jump.max()), float((along > 0.4).mean())


def measure(picture: Picture) -> dict[str, Any]:
    """The numbers a picture is judged by. Shares are of the whole picture, places 0 to 1 from the top left."""
    small = smaller(picture)
    lab = oklab(small.rgb)
    light = lab[..., 0]
    height, width = light.shape
    pixels = light.size
    sky = ~np.isfinite(small.depth)
    found: dict[str, Any] = {"roll": picture.roll, "sky": float(sky.mean())}
    low, dark, middle, bright, high = (float(v) for v in np.percentile(light, (2.0, 10.0, 50.0, 90.0, 98.0)))
    found.update(darkest=low, dark=dark, light=middle, bright=bright, brightest=high)
    found["burnt"] = float((light > 0.955).mean())
    found["edge"] = 0.0 if picture.indoors or picture.through else float((sky & (small.rise < -0.015)).mean())

    # What there is to see: places that are not all one tone.
    fine = lab - blur(lab, 0.012 * width)
    detail = np.sqrt(blur((fine ** 2).sum(axis=-1), 0.02 * width))
    found["detail"] = float((detail > 0.007).mean())
    front = slice(round(0.65 * height), None)
    found["front"] = 1.0 if sky[front].mean() > 0.3 else float((detail[front] > 0.012).mean())

    draw = drawing(lab)
    wide = blur(draw, 0.03 * width)
    top = float(wide.max())
    row, column = np.unravel_index(int(np.argmax(wide)), wide.shape)
    found["draw"] = (float((column + 0.5) / width), float((row + 0.5) / height))
    found["focus"] = top / max(float(wide.mean()), 1e-9)  # how much more than the rest the place that draws most does
    columns = (np.arange(width, dtype=np.float64) + 0.5) / width
    weight = draw.sum(axis=0) + 1e-9
    found["balance"] = float((columns * weight).sum() / weight.sum())
    # How the picture changes from side to side against how it changes from top to bottom.
    rows = lab.mean(axis=1, keepdims=True)
    across = float(np.linalg.norm(blur(lab, 0.03 * width) - rows, axis=-1).mean())
    found["change"] = across / max(float(np.linalg.norm(rows - lab.mean(axis=(0, 1)), axis=-1).mean()), 1e-9)
    found["stop"] = float(blur(weight[None], 0.04 * width).max() / weight.mean())
    line, strength, straight = _division(lab)
    found.update(line=line, line_strength=strength, line_straight=straight)

    steps = np.zeros(0) if picture.through else _steps(small, lab)
    found["outlines"] = float(len(steps) / pixels)
    found["apart"] = float((steps > 0.07).mean()) if len(steps) else 1.0

    near = small.depth[~sky]
    found["near"], found["far"] = (float(v) for v in np.percentile(near,
                                                                   (5.0, 95.0))) if len(near) else (math.inf, math.inf)
    found["blocked"], found["blocked_at"] = (0.0, None) if picture.through else _blocked(small)
    found["indoors"], found["alone"] = picture.indoors, picture.alone
    found["subject"] = None if small.subject is None else _subject(small, lab, wide)
    return found


def _blocked(small: Picture) -> tuple[float, tuple[float, float, float, float] | None]:
    """The largest share of the picture that one thing takes which is far nearer than the rest and hides it."""
    worst, at = 0.0, None
    total = small.owner.size
    for owner in np.unique(small.owner[small.owner >= 0]).tolist():
        mine = small.owner == owner
        share = float(mine.sum() / total)
        if share <= max(worst, 0.12) or (small.subject is not None and bool((mine & small.subject).any())):
            continue
        own = small.depth[mine]
        rest = small.depth[~mine & np.isfinite(small.depth)]
        if len(rest) < 0.05 * total:
            continue  # it stands before nothing but the sky
        behind = float(np.median(rest))
        close, away = (float(v) for v in np.percentile(own, (5.0, 95.0)))
        # Not the ground, which goes on from the feet into the distance. A small one has to be very near.
        if away < 3.0 * close and float(np.median(own)) < (0.35 if share > 0.25 else 0.12) * behind:
            worst, at = share, _box(mine)
    return worst, at


def _subject(small: Picture, lab: Floats, wide: Floats) -> dict[str, Any]:
    """The numbers of a picture's subject."""
    mine = cast(Bools, small.subject)
    share = float(mine.mean())
    if share <= 0.0:
        return {"share": 0.0, "hidden": 1.0, "box": None, "cut": 0.0, "apart": 0.0, "touch": None, "drawn": 0.0}
    width = mine.shape[1]
    left, top, right, bottom = _box(mine)
    border = np.concatenate([mine[0], mine[-1], mine[:, 0], mine[:, -1]])
    ring = _around(mine, 1) & ~mine
    # Its colour against what is round it, along its outline: each side blurred by itself.
    inner = mine & _around(~mine, 1)
    apart = 1.0
    outer = _around(mine, max(2, round(0.012 * width))) & ~mine
    if inner.any() and outer.any():
        reach = 0.012 * width
        weight_in, weight_out = blur(mine.astype(np.float64), reach), blur((~mine).astype(np.float64), reach)
        own = blur(lab * mine[..., None], reach) / np.maximum(weight_in, 1e-6)[..., None]
        other = blur(lab * ~mine[..., None], reach) / np.maximum(weight_out, 1e-6)[..., None]
        off = np.linalg.norm(own - other, axis=-1)[inner | ring]
        apart = float((off > 0.06).mean())
    around = max(1.0, 2.0 * float(mine.any(axis=0).sum() + mine.any(axis=1).sum()))
    return {"share": share,
            "hidden": 0.0 if small.whole is None else float(np.clip(1.0 - share / max(small.whole, 1e-6), 0.0, 1.0)),
            "box": (left, top, right, bottom), "cut": float(border.sum() / around),
            "apart": apart, "touch": _touching(small, mine),
            "drawn": float(wide[_around(mine, max(1, round(0.02 * width)))].max() / max(float(wide.max()), 1e-9))}


def _touching(small: Picture, mine: Bools) -> float | None:
    """How far the subject's top is from the skyline beside it, a share of the height, if they all but meet; None if
    not."""
    height, width = mine.shape
    tops = np.flatnonzero(mine.any(axis=0))
    rows = np.argmax(mine[:, tops], axis=0)
    top = int(rows.min())
    if top < 2 or len(tops) > 0.6 * width:
        return None
    sky = ~np.isfinite(small.depth)
    first, last = int(tops[0]), int(tops[-1])
    reach = max(3, round(0.04 * width))
    beside = [c for c in (*range(max(0, first - reach), first), *range(last + 1, min(width, last + 1 + reach)))]
    lines = [int(np.argmin(sky[:, c])) for c in beside if sky[0, c] and not sky[:, c].all()]
    if len(lines) < 3:
        return None
    off = (float(np.median(lines)) - top) / height
    return off if abs(off) < 0.012 and float(np.std(lines)) / height < 0.02 else None


# -- What is wrong with it ------------------------------------------------------------------------


def _over(value: float, limit: float, worst: float) -> float:
    """How bad a number is: 0 at its limit, 1 at its worst."""
    return float(np.clip((value - limit) / (worst - limit), 0.0, 1.0))


def _side(x: float) -> str:
    return "left" if x < 0.5 else "right"


def _place(x: float, y: float) -> str:
    """A place in a picture in words."""
    down = "top" if y < 0.34 else "bottom" if y > 0.66 else ""
    along = "left" if x < 0.34 else "right" if x > 0.66 else ""
    return " ".join(part for part in (down, along) if part) or "middle"


def _percent(share: float) -> str:
    return f"{100.0 * share:.0f} %" if share >= 0.095 else f"{100.0 * share:.1f} %"


def judge(found: Mapping[str, Any]) -> list[Fault]:
    """What is wrong with a picture, the worst first, from what ``measure`` found."""
    faults: list[Fault] = []

    def add(kind: str, says: str, points: float, at: tuple[float, float, float, float] | None = None) -> None:
        faults.append(Fault(kind, says, at, round(points, 1)))

    roll = float(found["roll"])
    if 0.7 <= abs(roll) <= 12.0:
        add("TILTED", f"It drops {abs(roll):.1f} degrees to the {'left' if roll > 0.0 else 'right'}",
            10.0 + 10.0 * _over(abs(roll), 0.7, 5.0))
    its, alone = found["subject"], bool(found["alone"])
    # A subject that is large enough is something to see, whatever is round it.
    bare = float(found["detail"]) < 0.35 and (its is None or its["share"] < 0.05)
    if bare:
        add("BARE", f"Only {_percent(found['detail'])} of the picture is not one even tone",
            8.0 + 42.0 * _over(-found["detail"], -0.35, 0.0))
    if found["edge"] > 0.003 and not alone:
        add("WORLDS_EDGE", f"One looks past the end of the ground in {_percent(found['edge'])} of the picture",
            5.0 + 20.0 * _over(found["edge"], 0.003, 0.06))
    if found["blocked"] > 0.0:
        add("BLOCKED", f"It takes {_percent(found['blocked'])} of the picture and hides what is behind it",
            12.0 + 23.0 * _over(found["blocked"], 0.12, 0.6), found["blocked_at"])
    _judge_light(found, add, bare)
    if not bare and not alone:
        _judge_layout(found, add)
    if its is not None:
        _judge_subject(found, its, add)
    return sorted(faults, key=lambda fault: -fault.points)


_Add = Callable[..., None]


def _judge_light(found: Mapping[str, Any], add: _Add, bare: bool) -> None:
    """Lights and darks."""
    if found["burnt"] > 0.4 or (found["light"] > 0.82 and not found["alone"]):
        add("BURNT", f"Half of it is lighter than {_percent(found['light'])} grey",
            15.0 + 15.0 * _over(found["light"], 0.82, 0.96))
    elif found["bright"] < 0.4 and (found["light"] < 0.28 or found["brightest"] < 0.42):
        add("DARK", f"Nine tenths of it are darker than {_percent(found['bright'])} grey",
            15.0 + 15.0 * _over(-found["light"], -0.28, -0.1))
    elif found["brightest"] - found["darkest"] < 0.28 and not bare:
        span = _percent(found["brightest"] - found["darkest"])
        add("PALE", f"From its darkest to its lightest are only {span} of the way from black to white", 
            10.0 + 10.0 * _over(found["darkest"] - found["brightest"], -0.28, -0.1))
    if found["outlines"] > 0.02 and found["apart"] < 0.5 and not found["alone"]:
        add("MELTING", f"Along {_percent(1.0 - found['apart'])} of the outlines there is no difference to what is behind",
            8.0 + 12.0 * _over(-found["apart"], -0.5, -0.2))


def _judge_layout(found: Mapping[str, Any], add: _Add) -> None:
    """Where things lie in the picture."""
    if found["line_strength"] > 0.1 and found["line_straight"] > 0.85 and abs(found["line"] - 0.5) < 0.035:
        add("HALVED", "A line runs straight across its middle", 6.0 + 4.0 * _over(-abs(found["line"] - 0.5), -0.035, 0.0),
            (0.0, found["line"] - 0.01, 1.0, found["line"] + 0.01))
    x, y = found["draw"]
    if not found["indoors"] and found["change"] < 0.5 and found["stop"] < 1.2:
        add("BANDS", "It is much the same from its left to its right side",
            5.0 + 5.0 * _over(-found["change"], -0.5, -0.25))
    if found["front"] < 0.25:
        add("EMPTY_FRONT", f"Only {_percent(found['front'])} of its lower third is not one even tone", 4.0 + 4.0
            * _over(-found["front"], -0.25, 0.0), (0.0, 0.65, 1.0, 1.0))
    if found["focus"] < 1.8:
        add("SCATTERED", f"What draws most, at the {_place(x, y)}, draws only {found['focus']:.1f} times as much as the rest",
            6.0 + 6.0 * _over(-found["focus"], -1.8, -1.4))
    elif min(x, 1.0 - x) < 0.05 or min(y, 1.0 - y) < 0.05:
        add("DRAWN_OUT", f"What draws the eye most is at the {_place(x, y)} edge", 8.0, _spot(x, y))
    if abs(found["balance"] - 0.5) > 0.16:
        add("LOPSIDED", f"What there is to see is on the {_side(found['balance'])}",
            6.0 + 8.0 * _over(abs(found["balance"] - 0.5), 0.16, 0.3))


def _spot(x: float, y: float) -> tuple[float, float, float, float]:
    return max(x - 0.06, 0.0), max(y - 0.1, 0.0), min(x + 0.06, 1.0), min(y + 0.1, 1.0)


def _judge_subject(found: Mapping[str, Any], its: Mapping[str, Any], add: _Add) -> None:
    """The subject: whether it shows, where it is, and whether it stands out."""
    if its["share"] <= 0.0005:
        add("HIDDEN", "It does not show at all", 40.0)
        return
    left, top, right, bottom = box = its["box"]
    x, y = 0.5 * (left + right), 0.5 * (top + bottom)
    if its["hidden"] > 0.4:
        add("HIDDEN", f"Something stands in front of {_percent(its['hidden'])} of it",
            12.0 + 18.0 * _over(its["hidden"], 0.4, 0.9), box)
    if its["share"] < 0.006:
        add("SMALL", f"It takes only {_percent(its['share'])} of the picture",
            10.0 + 10.0 * _over(-its["share"], -0.006, 0.0), box)
    elif its["share"] > 0.65:
        add("FILLED", f"It takes {_percent(its['share'])} of the picture", 8.0, box)
    elif its["cut"] > 0.1:
        edge = _side(x) if left <= 0.0 or right >= 1.0 else "upper" if top <= 0.0 else "lower"
        add("CUT", f"The {edge} edge of the picture goes through it",
            10.0 + 8.0 * _over(its["cut"], 0.1, 0.4), box)
    elif not 0.13 < x < 0.87 or not 0.08 < y < 0.92:
        add("AT_EDGE", f"It is at the {_place(x, y)}", 10.0, box)
    if its["apart"] < 0.45:
        add("FAINT", f"Along {_percent(1.0 - its['apart'])} of its outline it has the tone and colour of what is behind it",
            10.0 + 12.0 * _over(-its["apart"], -0.45, -0.1), box)
    if its["touch"] is not None:
        add("TOUCHING", "Its top is level with the skyline behind it", 6.0, box)
    if its["drawn"] < 0.55 and its["share"] >= 0.006:
        away = found["draw"]
        add("OUTSHONE", f"The eye goes to the {_place(*away)} first", 8.0 + 8.0 * _over(-its["drawn"], -0.55, -0.2),
            _spot(*away))


def score(faults: Sequence[Fault]) -> int:
    """100 for a picture in which nothing wrong was found, less for each fault."""
    return max(0, round(100.0 - sum(fault.points for fault in faults)))
