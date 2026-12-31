# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What is in each kind of room (``ROOMS``) and how it is laid out: a living room has its seats round a
fire or a television, a kitchen its sink under the window, a tavern its tables wherever there is room.
"""

from __future__ import annotations

__all__ = ("ROOMS", "RoomKind", "furnish_space")

import math
from collections.abc import Callable
from dataclasses import dataclass

from .plan import Placed, Space


@dataclass(frozen=True)
class RoomKind:
    """
    A kind of room.

    :ivar size: How wide, deep and high it is when nothing is said.
    :ivar style: The style that suits it.
    :ivar windows: Which walls get its windows, the first ones first.
    :ivar wet: Whether it is tiled.
    :ivar sill: How high its windows start, where that matters.
    :ivar door: Where along its front wall the door is, from -1 to 1.
    """

    label: str
    note: str
    size: tuple[float, float, float]
    lay: Callable[[Space], None]
    style: str = "MODERN"
    windows: str = "NEW"
    wet: bool = False
    sill: float | None = None
    door: float = 0.6


# -- What rooms have in common ---------------------------------------------------------------------


def _curtains(r: Space) -> None:
    for one in r.windows():
        if one.high - one.low > 0.8:
            top = min(one.high + 0.14, r.height - 0.05)
            # to the floor, or to the sill where something stands under it
            for foot in (0.015, max(one.low - 0.14, 0.2)):
                piece = r.make("CURTAINS", w=one.width, h=round(top - 0.02, 3), foot=round(foot, 3))
                x, y, turn = r.against(piece, one.wall, one.at)
                rect = Placed("CURTAINS", piece, x, y, 0.0, turn).rect
                if r.free(rect, foot, top, doors=False, access=False):
                    _ = r.put("CURTAINS", piece, x, y, turn, wall=one.wall)
                    break


def _pictures(r: Space, count: int, over: Placed | None = None) -> None:
    if over is not None and over.wall:
        x0, _, _, x1, _, _ = over.piece.bounds
        wide = x1 - x0
        foot = max(over.top + 0.25, 1.35)
        if wide > 1.7 and r.chance.random() < 0.55:  # three in a row
            rect = over.rect
            mid = (rect[0] + rect[2]) / 2.0 if over.wall in "NS" else (rect[1] + rect[3]) / 2.0
            for i in (-1, 0, 1):
                _ = r.hang("PICTURE", wall=over.wall, at=mid + 0.58 * i, z=foot, w=0.45, h=0.6)
        else:
            _ = r.hang("PICTURE", over=over, z=foot, w=round(min(1.2, 0.6 * wide), 2), h=0.7)
    for _ in range(count):
        w, h = r.chance.choice(((0.5, 0.65), (0.8, 0.55), (0.6, 0.45), (0.4, 0.5)))
        _ = r.hang("PICTURE", z=1.72 - h / 2.0, w=w, h=h)


def _plants(r: Space, count: int) -> None:
    for _ in range(count):
        piece = r.make("PLANT", h=round(r.chance.uniform(0.75, 1.5), 2))
        _ = r.wall("PLANT", piece, corner=1.6, window=0.5)


def _main_lamp(r: Space, *, foot: float = 2.1, over: Placed | None = None) -> None:
    """A lamp for the middle of the room, or several where it is large; one over a table hangs low."""
    if over is not None:
        rect = over.rect
        x, y = (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0
        wide = max(rect[2] - rect[0], rect[3] - rect[1])
        along = rect[2] - rect[0] >= rect[3] - rect[1]
        count = max(1, round(wide / 1.3))
        for i in range(count):
            off = (i - (count - 1) / 2.0) * wide / count
            _ = r.lamp("HANGING_LAMP", x + (off if along else 0.0), y + (0.0 if along else off), foot=over.top + 0.72,
                       power=38.0 / count ** 0.6)
        return
    across, along = max(1, round(r.width / 5.0)), max(1, round(r.depth / 5.0))
    each = 62.0 if across * along == 1 else 46.0
    grand = r.kit.name == "CLASSIC" and r.height > 2.6
    for i in range(across):
        for j in range(along):
            x, y = ((i + 0.5) / across - 0.5) * r.width, ((j + 0.5) / along - 0.5) * r.depth
            _ = r.lamp("CHANDELIER" if grand else "HANGING_LAMP", x, y, foot=foot,
                       power=each * max(1.0, r.area / across / along / 16.0) ** 0.5)


def _settings(r: Space, table: Placed, chairs: list[Placed]) -> None:
    """A place laid before each chair."""
    piece = r.make("PLACE_SETTING")
    rect = table.rect
    for chair in chairs:
        # In from the table's edge on the chair's side.
        c, s = math.cos(math.radians(chair.turn + 90.0)), math.sin(math.radians(chair.turn + 90.0))
        if table.kind == "ROUND_TABLE":
            out = (rect[2] - rect[0]) / 2.0 - 0.2
            mx, my = (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0
            a = math.atan2(chair.y - my, chair.x - mx)
            x, y = mx + out * math.cos(a), my + out * math.sin(a)
        elif abs(s) > abs(c):
            x, y = chair.x, rect[3] - 0.2 if s > 0 else rect[1] + 0.2
        else:
            x, y = rect[2] - 0.2 if c > 0 else rect[0] + 0.2, chair.y
        _ = r.put("PLACE_SETTING", piece, x, y, 90.0 * round((chair.turn + 180.0) / 90.0) if table.kind != "ROUND_TABLE"
                  else chair.turn + 180.0,
                  table.top, on=table)


def _wall_of_books(r: Space, share: float = 1.0, *, walls: str = "NEWS", tall: float = 2.1,
                   kind: str = "BOOKCASE") -> int:
    """Bookcases (or shop shelves) side by side along the free walls."""
    count = 0
    deep = 0.34 if kind == "BOOKCASE" else 0.55
    tall = min(tall, r.height - 0.15)
    for wall in walls:
        for a, b in r.gaps(wall, 0.0, tall, deep):
            fits = int((b - a - 0.04) / 0.92)
            wanted = round(fits * share)
            if wanted < 1:
                continue
            each = min((b - a - 0.04) / fits, 1.05) if share >= 1.0 else 0.92
            start = (a + b) / 2.0 - each * (wanted - 1) / 2.0
            for i in range(wanted):
                piece = r.make(kind, w=round(each - 0.052, 3), h=round(tall, 3))
                x, y, turn = r.against(piece, wall, start + i * each)
                count += r.try_put(kind, piece, x, y, turn, wall=wall) is not None
    return count


# -- The rooms -------------------------------------------------------------------------------------


def _living_room(r: Space) -> None:
    fire = r.kit.name in ("CLASSIC", "RUSTIC") and min(r.width, r.depth) >= 3.0
    wide = min(2.1, 0.42 * max(r.width, r.depth))
    focus = r.wall("FIREPLACE", middle=2.0, window=-1.5) if fire else r.wall("SIDEBOARD", w=round(max(wide, 1.0), 2),
                                                                             h=0.5, middle=2.0, window=-0.6)
    if focus is None:
        focus = r.wall("SIDEBOARD", w=1.0, h=0.5, middle=1.0)
    long = min(2.3, max(1.45, 0.45 * min(r.width, r.depth)))
    sofa = None
    if focus is not None:
        if fire:
            _ = r.on(focus, "CANDLES", "VASE", "CANDLES", at=((0.04, 0.5), (0.5, 0.5), (0.96, 0.5)))
            _ = r.hang("MIRROR" if r.kit.name == "CLASSIC" else "PICTURE", over=focus, z=focus.top + 0.42, w=0.8, h=0.7)
        else:
            _ = r.on(focus, "TELEVISION", at=((0.5, 0.6),), turn=0.0)
            _ = r.on(focus, "BOOKS", at=((0.04, 0.5),))
        rect = focus.rect
        beyond = {"N": rect[1] + r.depth / 2.0, "S": r.depth / 2.0 - rect[3], "E": rect[0] + r.width / 2.0,
                  "W": r.width / 2.0 - rect[2]}[focus.wall]
        for size in (long, 1.45):
            piece = r.make("SOFA", w=round(size, 2))
            deep = piece.bounds[4] - piece.bounds[1]
            # the way from the front of one to the front of the other, the sofa against the far wall
            back = beyond - deep
            gaps = [back - 0.03, 2.9, 2.5, 2.1, 1.8, 1.5] if back < 3.7 else [2.9, 3.2, 2.5, 2.1, 1.8]
            sofa = r.facing(focus, "SOFA", piece, [gap for gap in gaps if 1.3 <= gap <= back],
                            aside=(0.0, 0.25, -0.25, 0.5, -0.5))
            if sofa is not None:
                break
    if sofa is None:
        sofa = r.wall("SOFA", w=round(long, 2), middle=1.0)
    if sofa is None:
        sofa = r.wall("ARMCHAIR", corner=0.5)
    table = None
    if sofa is not None:
        front = sofa.piece.bounds[1]
        piece = r.make("COFFEE_TABLE")
        x, y = sofa.world(0.0, front - 0.5 - piece.bounds[4])
        table = r.try_put("COFFEE_TABLE", piece, x, y, sofa.turn, loose=True)
        r.keep_way(sofa, 0.5)  # to sit down on it
        half = sofa.piece.bounds[3]
        _ = r.rug(*sofa.world(0.0, front - 0.72), sofa.turn, 2.0 * half + 0.7, 2.3)
        armchair = r.make("ARMCHAIR")
        deep = armchair.bounds[4] - armchair.bounds[1]
        # Beside the table, far enough from it to sit down, a little askew where there is room for that.
        near = (piece.bounds[3] if table is not None else 0.0) + 0.5 + deep / 2.0
        for side in (1.0, -1.0):
            askew = side * r.chance.uniform(12.0, 28.0)
            for out, down, turned in ((near + 0.1, 0.95, askew), (near + 0.25, 0.8, askew), (near + 0.05, 1.05, 0.0),
                                      (near, 0.8, 0.0), (near + 0.2, 1.3, 0.0), (near + 0.45, 1.0, askew), (near, 1.5, 0.0)):
                x, y = sofa.world(side * out, front - down)
                if r.try_put("ARMCHAIR", armchair, x, y, sofa.turn - side * 90.0 + turned, loose=True, way=0.5):
                    break
        for side in (1.0, -1.0):
            if r.beside(sofa, "FLOOR_LAMP" if side > 0 else "BEDSIDE_TABLE", r.make("FLOOR_LAMP") if side > 0
                        else r.make("BEDSIDE_TABLE", w=0.42, h=0.5), side) \
                    and side < 0:
                _ = r.on(r.placed[-1], "TABLE_LAMP")
        if sofa.wall or _backed(r, sofa):
            _pictures(r, 0, _against(sofa))
    _ = r.on(table, *("BOOKS", "VASE", "MUG", "FRUIT_BOWL", "CANDLES")[:max(0, r.some(3))])
    spare = r.area - 12.0
    for _ in range(max(1, min(4, round(spare / 8.0)))):
        _ = r.wall("BOOKCASE", w=round(r.chance.uniform(0.8, 1.1), 2), h=min(2.05, r.height - 0.2), window=-0.5)
    if spare > 14.0:
        chest = r.wall("DRESSER")
        _ = r.on(chest, "VASE", "TABLE_LAMP")
        if desk := r.wall("DESK", window=1.0, w=1.2):
            _sit_at(r, desk)
    _finish(r, plants=2, pictures=2)


def _against(one: Placed) -> Placed:
    """The same piece with the wall behind it named."""
    turn = round(one.turn / 90.0) * 90.0 % 360.0
    wall = {0.0: "N", 270.0: "E", 180.0: "S", 90.0: "W"}[turn]
    return Placed(one.kind, one.piece, one.x, one.y, one.z, one.turn, one.on, wall)


def _backed(r: Space, one: Placed) -> bool:
    """Whether a piece out in the room has its back to a wall after all."""
    x, y = one.world(0.0, one.piece.bounds[4] + 0.12)
    return abs(x) > r.width / 2.0 or abs(y) > r.depth / 2.0


def _finish(r: Space, *, plants: float = 1.0, pictures: float = 1.0, lamp: bool = True, clock: float = 0.0) -> None:
    if lamp:
        _main_lamp(r)
    _curtains(r)
    if clock and r.some(clock):
        _ = r.hang("CLOCK", z=1.9)
    _pictures(r, r.some(pictures))
    _plants(r, r.some(plants))


def _sit_at(r: Space, desk: Placed, kind: str = "DESK_CHAIR") -> Placed | None:
    """A chair pulled up to a desk, at its front."""
    piece = r.make(kind)
    front = desk.piece.bounds[1]
    for tuck in (0.12, 0.0, 0.25):
        x, y = desk.world(0.0 if kind != "DESK_CHAIR" or desk.piece.bounds[3] < 0.65 else -0.12,
                          front + tuck + piece.bounds[1])
        if one := r.try_put(kind, piece, x, y, desk.turn + 180.0 + r.chance.uniform(-14.0, 14.0), loose=True,
                            walk=False, under=desk):
            return one
    return None


def _bedroom(r: Space) -> None:
    small = min(r.width, r.depth) < 2.7 or r.area < 9.0
    bed = None
    for wide in ((0.95, 0.85) if small else (1.6, 1.4, 0.95)):
        bed = r.wall("BED", w=wide, middle=0.0 if small else 1.4, corner=1.0 if small else 0.0, window=-0.8)
        if bed is not None:
            break
    else:  # a room with no floor to spare at its foot
        bed = r.wall("BED", w=0.85, corner=1.0, loose=True)
    if bed is not None:
        table = r.make("BEDSIDE_TABLE")
        for side in (1.0, -1.0):
            if one := r.beside(bed, "BEDSIDE_TABLE", table, side, 0.06):
                _ = r.on(one, "TABLE_LAMP", at=((0.5, 0.8),), turn=0.0)
                if r.some(0.6):
                    _ = r.on(one, r.chance.choice(("BOOKS", "MUG", "CANDLES")))
        x0, y0, _, x1, _, _ = bed.piece.bounds
        _ = r.rug(*bed.world(0.0, y0 + 0.55), bed.turn, x1 - x0 + 1.2, 1.9)
        _pictures(r, 0, bed)
        if r.area > 13.0:
            chest = r.make("CHEST") if r.kit.name in ("CLASSIC", "RUSTIC") else r.make("BENCH", w=1.2)
            x, y = bed.world(0.0, y0 - 0.06 - chest.bounds[4])
            _ = r.try_put("CHEST", chest, x, y, bed.turn, loose=True)
    for wide in (round(min(2.2, max(1.0, 0.09 * r.area)), 2), 0.9):
        if r.wall("WARDROBE", w=wide, h=min(2.05, r.height - 0.15), corner=0.8, window=-0.5):
            break
    if r.area > 9.5 and (chest := r.wall("DRESSER", w=1.05, middle=0.3)):
        _ = r.on(chest, "VASE", "BOOKS", "CANDLES")
        _ = r.hang("MIRROR", over=chest, z=chest.top + 0.3)
    if r.area > 14.0:
        if r.chance.random() < 0.5 and (desk := r.wall("DESK", w=1.15, window=1.2)):
            _ = r.on(desk, "TABLE_LAMP", "BOOKS", at=((0.05, 0.9), (0.9, 0.8)))
            _ = _sit_at(r, desk)
        elif (seat := r.wall("ARMCHAIR", window=0.8, corner=0.6)) is not None:
            _ = r.beside(seat, "FLOOR_LAMP", r.make("FLOOR_LAMP"), 1.0)
    if r.area > 22.0:
        _ = r.wall("BOOKCASE")
    _finish(r, plants=1, pictures=1)


def _kitchen(r: Space) -> None:
    deep, high = 0.66, 0.92
    light = {window.wall: 0.9 for window in r.windows()}
    runs = sorted(((b - a - 1.2 * abs((a + b) / 2.0) / r.length(wall) + light.get(wall, 0.0), wall, a, b)
                   for wall in "NEWS" for a, b in r.gaps(wall, 0.0, high, deep)), reverse=True)
    placed: list[Placed] = []
    if runs:
        _, wall, a, b = runs[0]
        placed = _kitchen_run(r, wall, a, b)
        # Round the corner, where there is one to go round and the room is deep enough.
        ends = {"N": (("W", 1.0), ("E", 1.0)), "S": (("W", -1.0), ("E", -1.0)), "E": (("S", 1.0), ("N", 1.0)),
                "W": (("S", -1.0), ("N", -1.0))}[wall]
        reach = r.length(wall) / 2.0
        for end, (other, _) in zip((a, b), ends, strict=True):
            if abs(abs(end) - reach) > 0.06 or r.length(other) < 2.9:
                continue
            for a2, b2 in r.gaps(other, 0.0, high, deep):
                meets = b2 if wall in "NE" else a2
                room = b2 - a2
                if room < 0.75 or abs(abs(meets) - (r.length(other) / 2.0 - deep)) > 0.12:
                    continue
                long = min(room - 0.03, 2.4, 0.45 * r.length(other))
                units = max(1, round(long / 0.6))
                piece = r.make("COUNTER", w=round(0.6 * units if 0.6 * units <= room else long, 3))
                w = piece.bounds[3] - piece.bounds[0]
                at = meets - w / 2.0 - 0.001 if wall in "NE" else meets + w / 2.0 + 0.001
                x, y, turn = r.against(piece, other, at)
                if one := r.try_put("COUNTER", piece, x, y, turn, wall=other, loose=True):
                    placed.append(one)
                    corner = r.make("WALL_CUPBOARD", w=round(w, 3))
                    _ = r.hang("WALL_CUPBOARD", corner, wall=other, at=at, z=1.45)
                break
            break
    counters = [one for one in placed if one.kind == "COUNTER"]
    wanted = ["BREAD_BOARD", "KETTLE", "FRUIT_BOWL", "BOTTLES", "MUG", "SOAP", "VASE", "MUG", "BOTTLES"]
    for kind in wanted[:r.some(6)]:
        if counters:
            _ = r.on(r.chance.choice(counters), kind)
    for one in placed:
        if one.kind == "COOKER":
            _ = r.on(one, *("POT", "KETTLE")[:max(1, r.some(1.4))], at=((0.15, 0.7), (0.85, 0.3)))
    if not any(one.kind == "FRIDGE" for one in r.placed):
        _ = r.wall("FRIDGE", corner=0.8)
    # Something to eat at: a table if there is room, and in a wide kitchen a worktop out in it.
    table = None
    for wide, margin in ((1.8, 0.85), (1.4, 0.75), (0.95, 0.62), (0.75, 0.5)):
        round_ = wide < 1.0
        table = r.middle("ROUND_TABLE" if round_ else "TABLE", r.make("ROUND_TABLE" if round_ else "TABLE", w=wide,
                                                                      **({} if round_ else {"d": 0.82})), margin,
                         loose=wide < 1.0)
        if table is not None:
            break
    if table is not None:
        chairs = r.around(table, "CHAIR", r.make("CHAIR"), ends=False)
        if r.some(0.7):
            _ = r.on(table, "FRUIT_BOWL", at=((0.5, 0.5),))
        _ = r.on(table, *("MUG", "PAPERS", "MUG")[:min(len(chairs), r.some(2))])
        _main_lamp(r, over=table)
        if r.area > 13.0:
            _main_lamp(r, foot=2.25)
    else:
        _main_lamp(r, foot=2.2)
    if r.area > 15.0 and (one := r.wall("SIDEBOARD", w=1.4, h=0.85)):
        _ = r.on(one, "VASE", "BOTTLES")
    _curtains(r)
    if r.some(0.8):
        _ = r.hang("CLOCK", z=1.95)
    _pictures(r, r.some(0.7))
    _plants(r, r.some(1.0))


def _kitchen_run(r: Space, wall: str, a: float, b: float) -> list[Placed]:
    """Fridge, cooker and sink with worktops between, the sink at the window and the cooker away from it."""
    long = b - a - 0.02
    windows = [one for one in r.windows() if one.wall == wall]
    fridge = 0.68 if long >= 2.7 else 0.0
    cooker = 0.92 if long >= 3.0 else 0.62
    sink = 0.9 if long >= 2.2 else 0.6
    if long < cooker + sink:
        cooker = 0.0 if long < 1.2 else 0.6
        sink = min(0.6, long)
    left = long - fridge - cooker - sink
    best: tuple[float, bool, float] | None = None
    steps = max(1, int(left / 0.1))
    for flip in (False, True):
        for i in range(steps + 1):
            # the worktop between the fridge and the cooker; as much again after it, then the sink
            first = left * i / steps
            spans: list[tuple[str, float, float]] = []
            at = 0.0
            half = (left - first) / 2.0
            for kind, wide in (("FRIDGE", fridge), ("COUNTER", first), ("COOKER", cooker), ("COUNTER", half),
                               ("SINK", sink), ("COUNTER", half)):
                if wide > 0.0:
                    spans.append((kind, at, at + wide))
                at += wide
            score = 0.0
            for kind, s, e in spans:
                s, e = (long - e, long - s) if flip else (s, e)
                mid = a + 0.01 + (s + e) / 2.0
                for one in windows:
                    over = abs(mid - one.at) < (e - s) / 2.0 + one.width / 2.0
                    score -= 6.0 * (kind == "FRIDGE" and over) + 4.0 * (kind == "COOKER" and over)
                if kind == "SINK" and windows:
                    score -= min(abs(mid - one.at) for one in windows)
                if kind == "COUNTER":
                    score -= 1.5 * (e - s < 0.3)
            score -= 0.1 * abs(first - half)
            if best is None or score > best[0]:
                best = score, flip, first
    assert best is not None
    _, flip, first = best
    half = (left - first) / 2.0
    made: list[Placed] = []
    at = 0.0
    for kind, wide in (("FRIDGE", fridge), ("COUNTER", first), ("COOKER", cooker), ("COUNTER", half), ("SINK", sink),
                       ("COUNTER", half)):
        if wide <= 0.12:
            at += wide
            continue
        s, e = (long - at - wide, long - at) if flip else (at, at + wide)
        at += wide
        mid = a + 0.01 + (s + e) / 2.0
        if kind == "FRIDGE":
            piece = r.make("FRIDGE", w=round(wide - 0.02, 3))
        elif kind == "COOKER":
            piece = r.make("COOKER", w=round(wide - 0.024, 3), up=round(r.height + 0.02, 3))
        elif kind == "SINK":
            piece = r.make("COUNTER", w=round(wide - 0.001, 3), kind="SINK")
        else:
            piece = r.make("COUNTER", w=round(wide - 0.001, 3))
        x, y, turn = r.against(piece, wall, mid)
        rect = Placed(kind, piece, x, y, 0.0, turn).rect
        if not r.free(rect, 0.0, min(piece.bounds[5], r.height), slack=0.02):
            continue
        made.append(r.put("COUNTER" if kind == "SINK" else kind, piece, x, y, turn, wall=wall))
        if kind == "COOKER" and piece.bounds[5] < 1.5:
            _ = r.hang("HOOD", wall=wall, at=mid, z=1.62, w=round(min(wide, 0.9) - 0.02, 3),
                       h=round(max(r.height - 1.62, 0.45), 3))
        elif kind in ("COUNTER", "SINK") and wide > 0.3:
            _ = r.hang("WALL_CUPBOARD", wall=wall, at=mid, z=1.45, w=round(wide - 0.002, 3))
    return made


def _dining_room(r: Space) -> None:
    long_x = r.width >= r.depth
    table = None
    for long in (max(1.4, round(min(0.55 * max(r.width, r.depth), 3.6), 2)), 1.8, 1.4):
        table = r.middle("TABLE", r.make("TABLE", w=long, d=1.0), 0.95, turns=(0.0,) if long_x else (90.0,), centre=3.0)
        if table is not None:
            break
    if table is None:
        table = r.middle("ROUND_TABLE", r.make("ROUND_TABLE", w=1.0), 0.6, loose=True)
    if table is None:  # in the smallest, against a wall
        table = r.wall("TABLE", r.make("TABLE", w=1.2, d=0.8), window=0.5)
    if table is not None:
        rect = table.rect
        x, y = (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0
        _ = r.rug(x, y, 0.0, rect[2] - rect[0] + 1.5, rect[3] - rect[1] + 1.5)
        chairs = r.around(table, "CHAIR", r.make("CHAIR"))
        if r.things > 0.0:
            _settings(r, table, chairs)
        if r.some(1.0):
            _ = r.on(table, "VASE" if r.kit.name != "RUSTIC" else "CANDLES", at=((0.5, 0.5),))
            if max(rect[2] - rect[0], rect[3] - rect[1]) > 1.7:
                _ = r.on(table, "CANDLES", "CANDLES", at=((0.27, 0.5), (0.73, 0.5)))
        if r.kit.name in ("CLASSIC", "RUSTIC"):
            _ = r.lamp("CHANDELIER", x, y, foot=1.55, power=70.0)
        else:
            _main_lamp(r, over=table)
    if r.kit.name in ("CLASSIC", "RUSTIC") and r.area > 16.0 and (fire := r.wall("FIREPLACE", middle=2.0, window=-1.0)):
        _ = r.on(fire, "CANDLES", "VASE", "CANDLES", at=((0.05, 0.5), (0.5, 0.5), (0.95, 0.5)))
        _ = r.hang("MIRROR", over=fire, z=fire.top + 0.4, w=0.9, h=0.7)
    if one := r.wall("SIDEBOARD", w=round(min(1.8, 0.4 * max(r.width, r.depth)), 2), h=0.85, middle=1.0):
        _ = r.on(one, "BOTTLES", "FRUIT_BOWL", "TABLE_LAMP", "TABLE_LAMP",
                 at=((0.3, 0.5), (0.6, 0.5), (0.02, 0.5), (0.98, 0.5)))
        _pictures(r, 0, one)
    if r.area > 14.0:
        _ = r.wall("BOOKCASE", w=1.0, full=0.5)
    _finish(r, plants=1.5, pictures=2, lamp=table is None or r.area > 24.0)


def _bathroom(r: Space) -> None:
    long = max(r.width, r.depth)
    bath = r.wall("BATH", w=1.7 if long > 2.3 else 1.5, corner=1.2, window=0.4) if r.area > 3.9 else None
    if bath is None or r.area > 7.0:
        for size in (0.9, 0.8):
            if r.wall("SHOWER", w=size, d=size, corner=2.5, window=-1.0, h=min(2.05, r.height - 0.1)):
                break
    basin = r.wall("WASHBASIN", w=0.55 if r.area < 4.5 else 0.8 if r.area < 8.0 else 1.1, middle=0.4,
                   window=-1.2) or r.wall("WASHBASIN", w=0.5)
    if basin is not None:
        _ = r.on(basin, "SOAP", at=((0.0, 0.8),))
        mirror = r.hang("MIRROR", over=basin, z=1.25)
        rect = basin.rect
        mid = (rect[0] + rect[2]) / 2.0 if basin.wall in "NS" else (rect[1] + rect[3]) / 2.0
        if mirror is not None:
            for side in (-1.0, 1.0):
                _ = r.hang("WALL_LAMP", wall=basin.wall, at=mid + side * 0.52, z=1.5)
    if r.wall("TOILET", corner=0.3, window=-0.2) is not None and r.some(0.5):
        _ = r.hang("PICTURE", over=r.placed[-1], z=1.45, w=0.4, h=0.5)
    _ = r.hang("TOWEL_RAIL", z=0.85, middle=0.2)
    if r.area > 5.0 and (stool := r.wall("STOOL", corner=0.4)):
        towels = r.make("TOWELS")
        if r.things > 0.0:
            _ = r.put("TOWELS", towels, *stool.world(0.0, 0.0), stool.turn, stool.top, on=stool)
    if r.area > 6.0:
        _ = r.wall("DRESSER", w=0.6, h=0.9)
        _ = r.on(r.placed[-1], "TOWELS", "CANDLES")
    if bath is not None:
        _ = r.rug(*bath.world(0.0, bath.piece.bounds[1] - 0.42), bath.turn, 1.1, 0.65)
    _main_lamp(r, foot=2.2)
    _plants(r, r.some(1.0))


def _study(r: Space) -> None:
    out = r.kit.name in ("CLASSIC", "RUSTIC") and min(r.width, r.depth) >= 3.0
    wide = 1.5 if r.area > 8.0 else 1.15
    desk = None
    if out:  # out in the room, whoever sits at it with their back to a wall
        for wall in ("N", "E", "W"):
            piece = r.make("DESK", w=wide)
            x, y, turn = r.against(piece, wall, 0.0)
            deep = piece.bounds[4] - piece.bounds[1]
            dx, dy = {"N": (0.0, -1.0), "E": (-1.0, 0.0), "W": (1.0, 0.0)}[wall]
            far = 1.05
            # Turned about, so its drawers are to the wall.
            x, y = x + dx * (far + deep), y + dy * (far + deep)
            if desk := r.try_put("DESK", piece, x - dx * (piece.bounds[4] + piece.bounds[1]),
                                 y - dy * (piece.bounds[4] + piece.bounds[1]), turn + 180.0):
                break
    if desk is None:
        desk = r.wall("DESK", w=wide, window=1.6, middle=0.4)
    if desk is not None:
        _ = r.on(desk, "COMPUTER", at=((0.42, 0.75),), turn=0.0)
        _ = r.on(desk, "TABLE_LAMP", "BOOKS", at=((0.02, 0.9), (0.98, 0.85)))
        _ = r.on(desk, *("PAPERS", "MUG", "OPEN_BOOK")[:r.some(2)])
        _ = _sit_at(r, desk)
        rect = desk.rect
        _ = r.rug((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0, desk.turn, 2.6, 2.2)
    if r.area > 9.0 and (seat := r.wall("ARMCHAIR", corner=1.4, window=0.4)):
        _ = r.beside(seat, "FLOOR_LAMP", r.make("FLOOR_LAMP"), 1.0) or r.beside(seat, "FLOOR_LAMP",
                                                                                r.make("FLOOR_LAMP"), -1.0)
    _ = _wall_of_books(r, 1.0 if r.kit.name in ("CLASSIC", "RUSTIC") else 0.5)
    _finish(r, plants=1.4, pictures=2, clock=0.6)


def _tavern(r: Space) -> None:
    long = max(r.width, r.depth)
    if r.area > 14.0:
        for wide in (min(4.2, round(0.45 * long, 1)), 2.0, 1.5):
            if bar := r.wall("BAR", w=wide, gap=0.95, middle=-0.3, window=-0.6, order=0.2):
                rect = bar.rect
                mid = (rect[0] + rect[2]) / 2.0 if bar.wall in "NS" else (rect[1] + rect[3]) / 2.0
                for z in (1.15, 1.72):
                    _ = r.hang("WALL_SHELF", wall=bar.wall, at=mid, z=z, w=round(min(wide - 0.3, 2.6), 2), drinks=True)
                stool = r.make("BAR_STOOL")
                count = int((wide - 0.2) / 0.68)
                for i in range(count):
                    x, y = bar.world((i - (count - 1) / 2.0) * 0.68, bar.piece.bounds[1] - 0.16)
                    if r.chance.random() < 0.85:
                        _ = r.try_put("BAR_STOOL", stool, x, y, bar.turn + r.chance.uniform(-40.0, 40.0), loose=True,
                                      walk=False)
                _ = r.on(bar, *("MUG", "CANDLES", "BOTTLES", "MUG", "MUG", "BOTTLES",
                                "BREAD_BOARD")[:r.some(1.6 * wide)])
                break
    if r.area > 18.0 and (fire := r.wall("FIREPLACE", middle=1.5, window=-1.0)):
        _ = r.on(fire, "CANDLES", "MUG", "CANDLES", at=((0.05, 0.5), (0.4, 0.5), (0.95, 0.5)))
        _ = r.hang("PICTURE", over=fire, z=fire.top + 0.35, w=0.8, h=0.55)
    barrel = r.make("BARREL")
    for _ in range(max(1, round(r.area / 16.0))):
        _ = r.wall("BARREL", barrel, corner=1.3)
    for _ in range(r.some(r.area / 24.0)):
        _ = r.wall("CRATE", corner=0.8)
    # Tables wherever there is still room, long ones first.
    chair, bench, stool = r.make("CHAIR"), None, r.make("STOOL")
    kinds = [("TABLE", r.make("TABLE", w=1.9, d=0.8), 0.72), ("ROUND_TABLE", r.make("ROUND_TABLE", w=1.05), 0.62),
             ("TABLE", r.make("TABLE", w=1.2, d=0.75), 0.62)]
    tables: list[Placed] = []
    for i in range(40):
        kind, piece, margin = kinds[i % 3]
        one = r.middle(kind, piece, margin, centre=0.0)
        if one is None:
            others = [spec for spec in kinds if spec[1] is not piece]
            one = next((made for spec in others if (made := r.middle(*spec, centre=0.0)) is not None), None)
        if one is None:
            break
        tables.append(one)
        x0, y0, _, x1, y1, _ = one.piece.bounds
        if one.kind == "TABLE" and x1 - x0 > 1.6:
            bench = bench or r.make("BENCH", w=1.6)
            for side, turn in ((y0 - 0.12, 180.0), (y1 + 0.12, 0.0)):
                _ = r.put("BENCH", bench, *one.world(0.0, side), one.turn + turn, access=False)
        else:
            _ = r.around(one, "CHAIR", chair if r.chance.random() < 0.5 else stool, ends=False, tuck=0.12)
        _ = r.on(one, "CANDLES", at=((0.5, 0.5),))
        _ = r.on(one, *("MUG", "MUG", "BOTTLES", "MUG", "BREAD_BOARD", "MUG")[:r.some(3.5)])
    across, along = max(1, round(r.width / 4.6)), max(1, round(r.depth / 4.6))
    for i in range(across):
        for j in range(along):
            _ = r.lamp("CHANDELIER", ((i + 0.5) / across - 0.5) * r.width, ((j + 0.5) / along - 0.5) * r.depth,
                       foot=2.05, power=60.0)
    for _ in range(max(2, round((r.width + r.depth) / 3.5))):
        _ = r.hang("WALL_LAMP", z=1.55)
    _pictures(r, r.some(1.5))


def _library(r: Space) -> None:
    big = min(r.width, r.depth) > 5.0
    long = min(2.4, round(0.4 * max(r.width, r.depth), 1))
    if r.area > 9.0 and (table := r.middle("TABLE", r.make("TABLE", w=max(long, 1.2), d=0.9), 0.95, centre=1.5)):
        _ = r.around(table, "CHAIR", r.make("CHAIR"), ends=False)
        _ = r.on(table, "TABLE_LAMP", *(("TABLE_LAMP",) if long > 1.8 else ()), at=((0.2, 0.5), (0.8, 0.5)), turn=0.0)
        _ = r.on(table, *("OPEN_BOOK", "BOOKS", "BOOKS", "PAPERS", "OPEN_BOOK")[:r.some(4)])
        rect = table.rect
        _ = r.rug((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0, table.turn, long + 1.6, 2.5)
    if r.area > 14.0 and (seat := r.wall("ARMCHAIR", window=2.0, corner=0.3)):
        _ = r.beside(seat, "FLOOR_LAMP", r.make("FLOOR_LAMP"), 1.0) or r.beside(seat, "FLOOR_LAMP",
                                                                                r.make("FLOOR_LAMP"), -1.0)
    _ = _wall_of_books(r, tall=2.4)
    if big:  # stacks out on the floor, back to back
        case = r.make("BOOKCASE", w=1.0, h=min(2.0, r.height - 0.3))
        for _ in range(int(r.area / 9.0)):
            one = r.middle("BOOKCASE", case, 1.0, centre=-0.3)
            if one is None:
                break
            x, y = one.world(0.0, 2.0 * case.bounds[4] + 0.005)
            back = Placed("BOOKCASE", case, x, y, 0.0, one.turn + 180.0)
            if r.free(back.rect, 0.0, 2.0) and r.walkable(back.rect):
                _ = r.put("BOOKCASE", case, x, y, one.turn + 180.0)
    _main_lamp(r, foot=2.3)
    _curtains(r)
    _pictures(r, r.some(1.0))
    _plants(r, r.some(1.0))


def _classroom(r: Space) -> None:
    # The board goes on the wall the room is longest away from, unless the door is in its middle.
    wall = "N" if r.depth >= 0.8 * r.width else "W"
    if any(one.wall == wall and one.kind != "WINDOW" for one in r.openings):
        wall = {"N": "S", "W": "E"}[wall]
    across, deep = r.length(wall), r.width if wall in "EW" else r.depth
    board = r.hang("BLACKBOARD", wall=wall, at=0.0, z=0.95, w=round(min(3.6, 0.55 * across), 2))
    turn = {"N": 180.0, "S": 0.0, "E": 90.0, "W": -90.0}[wall]  # a pupil's desk has its back to the board

    def spot(side: float, out: float) -> tuple[float, float]:
        return {"N": (side, r.depth / 2.0 - out), "S": (side, -r.depth / 2.0 + out), "E": (r.width / 2.0 - out, side),
                "W": (-r.width / 2.0 + out, side)}[wall]

    if deep > 4.0:
        desk = r.make("DESK", w=1.4)
        for side in (0.28 * across, -0.28 * across, 0.0):
            if teacher := r.try_put("DESK", desk, *spot(side, 1.25), turn):
                _ = r.on(teacher, "BOOKS", "PAPERS", "MUG", "TABLE_LAMP")
                _ = _sit_at(r, teacher)
                break
    desk, chair = r.make("SCHOOL_DESK"), r.make("CHAIR", w=0.42, d=0.44, h=0.8)
    columns = max(1, int((across - 0.9) / 1.25))
    rows = max(1, int((deep - 2.5 - 0.5) / 1.35))
    for row in range(rows):
        for column in range(columns):
            side = (column - (columns - 1) / 2.0) * min(1.45, (across - 0.9) / columns)
            x, y = spot(side, 2.5 + 0.25 + 1.35 * row)
            if one := r.try_put("SCHOOL_DESK", desk, x, y, turn + 180.0, loose=True, walk=False):
                cx, cy = one.world(0.0, desk.bounds[1] + 0.12 + chair.bounds[1])
                _ = r.try_put("CHAIR", chair, cx, cy, turn + r.chance.uniform(-7.0, 7.0), loose=True, walk=False,
                              under=one)
                if r.some(0.8):
                    _ = r.on(one, r.chance.choice(("BOOKS", "PAPERS", "OPEN_BOOK", "PAPERS")))
    if board is not None:
        _ = r.hang("CLOCK", wall=wall, at=min(across / 2.0 - 0.3, board.piece.bounds[3] + 0.35), z=1.9)
    for _ in range(max(1, round(r.area / 22.0))):
        _ = r.wall("BOOKCASE", h=1.3)
    across_, along = max(1, round(r.width / 3.5)), max(1, round(r.depth / 3.5))
    for i in range(across_):
        for j in range(along):
            _ = r.lamp("HANGING_LAMP", ((i + 0.5) / across_ - 0.5) * r.width, ((j + 0.5) / along - 0.5) * r.depth,
                       foot=2.25, power=42.0)
    _pictures(r, r.some(2.5))
    _plants(r, r.some(1.0))


def _shop(r: Space) -> None:
    door = r.doors()[0] if r.doors() else None
    near = None
    if door is not None:
        near = {"N": (door.at, r.depth / 2.0), "S": (door.at, -r.depth / 2.0), "E": (r.width / 2.0, door.at),
                "W": (-r.width / 2.0, door.at)}[door.wall]
    for wide in ((1.8, 1.5) if r.area > 14.0 else (1.3,)):
        if till := r.wall("SHOP_COUNTER", w=wide, gap=0.9, near=near):
            _ = r.on(till, *("BOTTLES", "PAPERS", "VASE")[:r.some(2)])
            mid = till.rect
            _ = r.hang("WALL_SHELF", wall=till.wall, at=(mid[0] + mid[2]) / 2.0 if till.wall in "NS"
                       else (mid[1] + mid[3]) / 2.0, z=1.5, w=round(wide - 0.2, 2),
                       drinks=r.kit.name in ("CLASSIC", "RUSTIC"))
            break
    row = r.make("SHOP_SHELVES", w=1.8, d=0.8, h=1.35, both=True)
    single = r.make("SHOP_SHELVES", w=1.2, d=0.8, h=1.35, both=True)
    _ = _wall_of_books(r, kind="SHOP_SHELVES", tall=1.95)
    first: float | None = None
    for _ in range(24):
        turns = (0.0, 90.0) if first is None else (first,)
        one = (r.middle("SHOP_SHELVES", row, 0.85, turns=turns, centre=-0.3)
               or r.middle("SHOP_SHELVES", single, 0.85, turns=turns, centre=-0.3))
        if one is None:
            break
        first = one.turn
    for _ in range(r.some(r.area / 10.0)):
        _ = r.wall("CRATE", near=near)
    across, along = max(1, round(r.width / 3.2)), max(1, round(r.depth / 3.2))
    for i in range(across):
        for j in range(along):
            _ = r.lamp("HANGING_LAMP", ((i + 0.5) / across - 0.5) * r.width, ((j + 0.5) / along - 0.5) * r.depth,
                       foot=2.2, power=40.0)
    _plants(r, r.some(1.0))


def _hall(r: Space) -> None:
    long = max(r.width, r.depth)
    if one := r.wall("DRESSER", w=round(min(1.0, 0.3 * long + 0.2), 2), d=0.34, middle=0.6):
        _ = r.on(one, "VASE", "TABLE_LAMP", "BOOKS", at=((0.1, 0.5), (0.9, 0.5)))
        _ = r.hang("MIRROR", over=one, z=one.top + 0.3)
    _ = r.wall("BENCH", w=round(min(1.2, 0.35 * long), 2))
    _ = r.rug(0.0, 0.0, 0.0, r.width - 0.7, r.depth - 0.7)
    if r.area > 7.0:
        _ = r.wall("WARDROBE", w=0.9, h=min(2.0, r.height - 0.2), corner=0.6)
    _finish(r, plants=1.0, pictures=2.5)


#: Every kind of room, by name.
ROOMS: dict[str, RoomKind] = {
    "LIVING_ROOM": RoomKind("Living Room", "A sofa and armchairs round a television or a fire", (5.0, 4.4, 2.7),
                            _living_room, windows="EWN"),
    "BEDROOM": RoomKind("Bedroom", "A bed with its tables and lamps, a wardrobe and a chest of drawers",
                        (4.0, 3.8, 2.6), _bedroom, windows="EWN"),
    "KITCHEN": RoomKind("Kitchen", "Worktops with a sink, a cooker and cupboards, and a table to eat at",
                        (4.4, 3.8, 2.6), _kitchen, windows="NEW", sill=1.08),
    "DINING_ROOM": RoomKind("Dining Room", "A laid table with chairs round it under its own lamp", (4.6, 4.0, 2.7),
                            _dining_room, windows="EWN"),
    "BATHROOM": RoomKind("Bathroom", "A bath, a basin with a mirror and a toilet, tiled", (2.8, 2.6, 2.5), _bathroom,
                         windows="NEW", wet=True, sill=1.35),
    "STUDY": RoomKind("Study", "A desk with a computer or a typewriter, bookcases and a chair to read in",
                      (3.8, 3.6, 2.7), _study, windows="NEW"),
    "TAVERN": RoomKind("Tavern", "A bar with stools, long tables, barrels and a fire", (9.0, 7.0, 3.2), _tavern,
                       "RUSTIC", windows="EWN", door=0.0),
    "LIBRARY": RoomKind("Library", "Walls of books, stacks, and a table to read at", (6.5, 5.5, 3.2), _library,
                        "CLASSIC", windows="NEW", door=0.0),
    "CLASSROOM": RoomKind("Classroom", "Rows of desks before a board and the teacher's desk", (7.0, 7.6, 3.0),
                          _classroom, windows="EW", door=0.8),
    "SHOP": RoomKind("Shop", "A counter with a till, shelves of goods along the walls and in rows", (7.0, 6.0, 3.0),
                     _shop, windows="SEW", door=0.0, sill=0.6),
    "HALL": RoomKind("Hall", "Somewhere to come in: a chest with a mirror, a bench and a runner", (2.4, 3.6, 2.6),
                     _hall, windows="EW", door=0.0),
}


def furnish_space(space: Space, kind: str) -> list[Placed]:
    """Lay out a room of a kind in ``space``; what was put there."""
    ROOMS[kind].lay(space)
    return space.placed
