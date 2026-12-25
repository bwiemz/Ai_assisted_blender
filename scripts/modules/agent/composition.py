# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Is it a good picture? What is wrong with how a landscape, a town or a room looks from a camera, in plain words and
with what helps; and what someone walking through it gets to see.

``evaluate`` renders the view small and measures it: whether the end of the world shows, whether near things stand out
from what is behind them, what draws the eye and where that is. Its sheet shows the picture beside its lights and
darks, what draws the eye, and what is near and far, for whoever judges it by eye. ``reframe`` turns the camera to
where the same measures come out best. ``walk`` goes along a path and tells where there is nothing to look at.

The score is about faults that can be measured. A picture without any is not yet a beautiful one.

Typical use::

    found = agent.composition.evaluate(sheet="/tmp/picture.png")
    for fault in found["faults"]:
        print(fault["what"], fault["says"], fault["fix"])
    agent.composition.reframe()                               # turn the camera a little, if that helps
    agent.composition.walk("Road", watch="Castle")            # what one sees on the way
"""

from __future__ import annotations

__all__ = ("FAULTS", "RECORD", "WALKED", "evaluate", "reframe", "walk")

import json
import math
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from . import _composing, _eye, _walking
from . import image as _image
from ._composing import FAULTS, Fault, Picture
from ._numbers import number, shown, whole
from ._result import returns
from ._stage import OWN, Stage, room_at, sphere, stage, subject_of

Floats = npt.NDArray[np.float64]

#: The scene's custom property that holds what was found last, as JSON.
RECORD = "agent_composition"
#: And of the last walk.
WALKED = "agent_walk"
_WIDER = 1.5  # how much more than the picture is rendered to look for a better one in it
_WIDEST = 1.9  # the most a picture reaches to a side, a metre away
#: Turning away from what is badly lit is no cure for the light.
_HELPED = {"BURNT": 0.0, "DARK": 0.0, "PALE": 0.0, "MELTING": 0.5}
_LEVEL = 12.0  # degrees: a camera tipped more to the side than this is meant to be
#: What turning must gain. The least fault costs 8, and one that is just at its limit comes and goes with the grain.
_GAIN = 10


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene")
    return scene


def _camera_of(scene: bpy.types.Scene, camera: object) -> bpy.types.Object:
    found = bpy.data.objects.get(camera) if isinstance(camera, str) else (scene.camera if camera is None else camera)
    if not isinstance(found, bpy.types.Object) or found.type != 'CAMERA':
        raise ValueError("the scene has no camera to look through; add one, or agent.shots suggests some"
                         if camera is None
                         else f"camera must be a camera object, not {shown(camera)}")
    if cast(bpy.types.Camera, found.data).type != 'PERSP':
        raise ValueError(f"camera: {found.name!r} has no perspective; only pictures as an eye sees them are judged")
    return found


# -- Taking the picture ---------------------------------------------------------------------------


def _engine() -> str:
    """The scene's own engine in a window; without one, or without a graphics card, EEVEE takes minutes and Cycles
    seconds."""
    if bpy.app.background:
        return "CYCLES"
    import gpu

    return "CYCLES" if gpu.platform.device_type_get() == 'SOFTWARE' else "AUTO"


def _colours(scene: bpy.types.Scene, camera: bpy.types.Object, size: int, samples: int) -> Floats:
    """The rendered picture."""
    from . import render

    with tempfile.TemporaryDirectory(prefix="agent-composition-") as folder:
        path = Path(folder) / "picture.png"
        _ = render.still(path, scene=scene, camera=camera, size=size, samples=samples, engine=_engine())
        return np.asarray(_image.read(path, origin="TOP")[..., :3], dtype=np.float64)


def _shown(scene: bpy.types.Scene) -> set[int]:
    """What a render shows as a surface: not the haze, which is drawn as a box round everything."""
    return {obj.session_uid for obj in scene.objects
            if not obj.hide_render and obj.display_type not in {'WIRE', 'BOUNDS'}}


def _spread(view: _eye.View) -> tuple[Floats, Floats]:
    """How far to the side and up each column and row of a picture looks, a metre away."""
    clip = view.to_clip
    across = (np.arange(view.width) + 0.5) / view.width * 2.0 - 1.0
    up = 1.0 - (np.arange(view.height) + 0.5) / view.height * 2.0
    return (across + clip[0, 2]) / clip[0, 0], (up + clip[1, 2]) / clip[1, 1]


def _ways(view: _eye.View) -> Floats:
    """The way each pixel looks, in the world, a metre long."""
    x, y = _spread(view)
    rays = np.stack(np.broadcast_arrays(x[None, :], y[:, None], -1.0), axis=-1)
    rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    return np.asarray(rays @ view.view_to_world[:3, :3].T)


def _roll(turn: Floats) -> float:
    """Degrees a camera is tipped to the side, clockwise; 0 for one that looks up or down."""
    if abs(float(turn[2, 2])) > 0.9:
        return 0.0
    return -math.degrees(math.atan2(float(turn[2, 0]), float(turn[2, 1])))


def _indoors(scene: bpy.types.Scene, eye: Floats) -> bool:
    """Whether there is something overhead all round: a room, a cave."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ways = sphere(80)
    ways = ways[ways[:, 2] > 0.25]
    hits = 0
    for way in ways:
        hit, _at, _normal, _face, obj, _matrix = scene.ray_cast(depsgraph, Vector(eye.tolist()), Vector(way.tolist()))
        hits += bool(hit) and obj is not None and OWN not in obj
    return hits > 0.9 * len(ways)


@dataclass(eq=False)
class _Taken:
    """A picture and where it was taken from."""

    picture: Picture
    view: _eye.View
    names: list[str]


def _take(scene: bpy.types.Scene, camera: bpy.types.Object, size: int, samples: int,
          about: Sequence[bpy.types.Object]) -> _Taken:
    """Look through a camera: the colours, what is where, and how far."""
    from .interior import rooms_in

    rgb = _colours(scene, camera, size, samples)
    view = _eye.through(camera, size)
    kept = _shown(scene)
    sight = _eye.see(view, only=kept)
    owners: dict[int, int] = {}
    names: list[str] = []
    for part in sight.parts:
        if part.owner.session_uid not in owners:
            owners[part.owner.session_uid] = len(names)
            names.append(part.owner.name)
    index = np.array([owners[part.owner.session_uid] for part in sight.parts] + [-1], dtype=np.int32)
    owner = index[sight.part]
    if rgb.shape[:2] != owner.shape:  # pixels that are not square
        rows = np.arange(owner.shape[0]) * rgb.shape[0] // owner.shape[0]
        rgb = rgb[rows][:, np.arange(owner.shape[1]) * rgb.shape[1] // owner.shape[1]]
    rooms = rooms_in(scene)
    inside = room_at(rooms, view.eye) is not None
    shells = {owners.get(bpy.data.objects[room["object"]].session_uid, -9) for room in rooms if room["see_in"]}
    subject = whole_ = None
    single = False
    if about:
        mine = {obj.session_uid for obj in about}
        subject = np.isin(owner, [owners[uid] for uid in mine if uid in owners])
        alone = _eye.see(view, sight.cache, only=mine & kept)
        whole_ = float((alone.part >= 0).mean())
        seen = [sight.parts[index].owner for index in np.unique(sight.part[sight.part >= 0]).tolist()]
        single = all(obj.session_uid in mine or OWN in obj for obj in seen)
    picture = Picture(rgb, sight.depth.copy(), owner.copy(), _ways(view)[..., 2], _roll(view.view_to_world[:3, :3]),
                      subject, whole_, inside or _indoors(scene, view.eye),
                      not inside and bool(np.isin(owner, list(shells)).any()), single)
    return _Taken(picture, view, names)


# -- What is told ---------------------------------------------------------------------------------


def _named(taken: _Taken, found: Mapping[str, Any]) -> str | None:
    """The object that draws the eye most."""
    picture = taken.picture
    height, width = picture.owner.shape
    x, y = found["draw"]
    rows, columns = np.ogrid[:height, :width]
    near = np.hypot((columns + 0.5) / width - x, ((rows + 0.5) / height - y) * height / width) < 0.03
    owners = picture.owner[near & (picture.owner >= 0)]
    return taken.names[int(np.bincount(owners).argmax())] if len(owners) else None


def _told(faults: Sequence[Fault]) -> list[dict[str, Any]]:
    return [{"kind": fault.kind, "what": FAULTS[fault.kind][0], "says": fault.says, "fix": FAULTS[fault.kind][1],
             "at": None if fault.at is None else [round(value, 3) for value in fault.at], "points": fault.points}
            for fault in faults]


def _numbers(found: Mapping[str, Any]) -> dict[str, float]:
    """The numbers that say something by themselves."""
    named = {"light": found["light"], "contrast": found["brightest"] - found["darkest"], "sky": found["sky"],
             "detail": found["detail"],
             "focus": found["focus"], "balance": found["balance"], "outlines": found["apart"], "roll": found["roll"]}
    its = found["subject"]
    if its is not None:
        named.update(subject=its["share"], subject_hidden=its["hidden"], subject_outline=its["apart"])
    return {key: round(float(value), 3) for key, value in named.items()}


def _about(scene: bpy.types.Scene, subject: object) -> tuple[str | None, list[bpy.types.Object]]:
    """The subject's name and all that belongs to it."""
    if subject is None:
        return None, []
    found = subject_of(scene, subject).objects
    if isinstance(subject, (str, bpy.types.Object)):
        return (subject if isinstance(subject, str) else subject.name), found
    return found[0].name, found


@returns("camera", "subject", "score", "faults", "draws", "numbers", "sheet",
         nested={"faults": ("kind", "what", "says", "fix", "at", "points"), "draws": ("object", "at")})
def evaluate(camera: bpy.types.Object | str | None = None, *,
             subject: bpy.types.Object | str | Sequence[bpy.types.Object | str] | None = None,
             sheet: str | Path | None = None,
             size: int = 480, samples: int = 16) -> dict[str, Any]:
    """
    Say what is wrong with the picture a camera shows. The scene is left as it is.

    :param camera: Default: the scene's camera.
    :param subject: What the picture is of (an object, its name, or several): whether it shows, stands out and draws
        the eye is judged too. A thing made of pieces, such as a town or a castle, counts as a whole. When nothing
        else shows, it is judged as a picture of that thing, not of a place.
    :param sheet: Also save the picture beside its lights and darks, what draws the eye, and what is near and far, with
        the faults framed in it, as this PNG.
    :param size: The longer side of the picture that is rendered, in pixels; it is measured at 192.
    :return: ``score`` (100 when nothing wrong was found) and ``faults``, the worst first: each its ``kind`` (a name
        in ``FAULTS``), ``what`` it is, what it ``says`` of this picture, what helps (``fix``), ``at`` (left, top,
        right and bottom, 0 to 1 from the top left; None for all of it) and the ``points`` it costs. ``draws`` is the
        ``object`` and the place (x, y) that draw the eye most, ``numbers`` some of what was measured, ``sheet`` its
        path or None.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For no camera, one without perspective, or an unknown subject.
    :raises RuntimeError: When nothing can be rendered here.
    """
    scene = _scene()
    eye = _camera_of(scene, camera)
    across, count = whole(size, "size", low=192, high=4096), whole(samples, "samples", low=1, high=4096)
    name, about = _about(scene, subject)
    taken = _take(scene, eye, across, count, about)
    found = _composing.measure(taken.picture)
    faults = _composing.judge(found)
    score = _composing.score(faults)
    path = None if sheet is None else _sheet(Path(bpy.path.abspath(str(sheet))), taken.picture, found, faults, score)
    told = {"camera": eye.name, "subject": name, "score": score, "faults": _told(faults),
            "draws": {"object": _named(taken, found), "at": [round(value, 3) for value in found["draw"]]},
            "numbers": _numbers(found), "sheet": None if path is None else str(path)}
    scene[RECORD] = json.dumps(told)
    return told


# -- The sheet ------------------------------------------------------------------------------------


def _frame(cell: Floats, box: tuple[float, float, float, float], colour: tuple[float, float, float],
           thick: int) -> None:
    """Draw a frame into a picture."""
    height, width = cell.shape[:2]
    left, right = (min(max(round(value * width), 0), width - 1) for value in (box[0], box[2]))
    top, bottom = (min(max(round(value * height), 0), height - 1) for value in (box[1], box[3]))
    for rows, columns in ((slice(top, top + thick), slice(left, right + 1)),
                          (slice(max(bottom - thick, 0), bottom + 1), slice(left, right + 1)),
                          (slice(top, bottom + 1), slice(left, left + thick)),
                          (slice(top, bottom + 1), slice(max(right - thick, 0), right + 1))):
        cell[rows, columns] = colour


def _sheet(path: Path, picture: Picture, found: Mapping[str, Any], faults: Sequence[Fault], score: int) -> Path:
    """The picture four times: as it is, its tones, what draws the eye, and near and far."""
    height, width = picture.depth.shape
    thin = max(1, width // 480)
    plain = picture.rgb.copy()
    for part in (1.0 / 3.0, 2.0 / 3.0):
        plain[:, round(part * width)] = 0.5 + 0.5 * plain[:, round(part * width)]
        plain[round(part * height)] = 0.5 + 0.5 * plain[round(part * height)]
    if picture.subject is not None and picture.subject.any():
        rows, columns = np.flatnonzero(picture.subject.any(axis=1)), np.flatnonzero(picture.subject.any(axis=0))
        _frame(plain, (columns[0] / width, rows[0] / height, columns[-1] / width, rows[-1] / height), (0.2, 0.9, 1.0),
               thin)
    for fault in faults:
        if fault.at is not None:
            _frame(plain, fault.at, (1.0, 0.25, 0.1), 2 * thin)
    lab = _composing.oklab(picture.rgb)
    light = _composing.blur(lab[..., :1], 0.012 * width)[..., 0]
    low, high = (float(v) for v in np.percentile(light, (2.0, 98.0)))
    steps = np.clip(np.floor((light - low) / max(high - low, 1e-6) * 4.0), 0.0, 3.0)
    tones = np.repeat((low + (steps + 0.5) / 4.0 * (high - low))[..., None], 3, axis=2)
    draw = _composing.drawing(lab)[..., None]
    grey = 0.35 * np.repeat(lab[..., :1], 3, axis=2)
    heat = np.concatenate([np.clip(2.2 * draw, 0.0, 1.0), np.clip(2.2 * draw - 0.9, 0.0, 1.0), np.zeros_like(draw)],
                          axis=2)
    eye = np.clip(grey + heat * draw ** 0.6, 0.0, 1.0)
    _frame(eye, (found["draw"][0] - 0.03, found["draw"][1] - 0.05, found["draw"][0] + 0.03, found["draw"][1] + 0.05),
           (1.0, 1.0, 1.0), thin)
    far = np.where(np.isfinite(picture.depth), picture.depth, np.nan)
    layers = np.full((height, width, 3), (0.75, 0.86, 0.95))
    if np.isfinite(far).any():
        ends = np.log(np.maximum(np.nanpercentile(far, (3.0, 97.0)), 1e-4))
        at = np.clip((np.log(np.maximum(far, 1e-4)) - ends[0]) / max(float(ends[1] - ends[0]), 0.2), 0.0, 0.999)
        colours = np.array(((0.85, 0.42, 0.16), (0.92, 0.75, 0.36), (0.45, 0.66, 0.62), (0.30, 0.45, 0.68)))
        there = np.isfinite(at)
        layers[there] = colours[(at[there] * 4.0).astype(np.int64)] * (0.55 + 0.45 * lab[there][:, :1])
    top = "nothing wrong found" if not faults else ", ".join(FAULTS[fault.kind][0].lower() for fault in faults[:3])
    grid = _image.grid([plain, tones, eye, layers], columns=2, origin="TOP", label_px=max(16, width // 28),
                       labels=[f"{score} of 100: {top}", "Lights and darks", "What draws the eye",
                               "Near (red) to far (blue)"])
    path.parent.mkdir(parents=True, exist_ok=True)
    return _image.write(path, grid, origin="TOP")


# -- A better frame -------------------------------------------------------------------------------


@contextmanager
def _wide(scene: bpy.types.Scene, camera: bpy.types.Object, turn: Floats,
          reach: tuple[float, float]) -> Generator[bpy.types.Object]:
    """For a while, a camera where ``camera`` is that sees more to every side: ``reach`` to the side and up, a metre
    away."""
    data = cast(bpy.types.Camera, cast(bpy.types.Camera, camera.data).copy())
    wide = bpy.data.objects.new("agent_composition", data)
    scene.collection.objects.link(wide)
    try:
        render = scene.render
        aspect = render.resolution_x * render.pixel_aspect_x / (render.resolution_y * render.pixel_aspect_y)
        longer = max(reach[0], reach[1] * aspect) if aspect >= 1.0 else max(reach[1], reach[0] / aspect)
        data.sensor_fit, data.sensor_width, data.lens = 'AUTO', 36.0, 18.0 / longer
        data.shift_x = data.shift_y = 0.0
        matrix = Matrix(turn.tolist()).to_4x4()
        matrix.translation = camera.matrix_world.translation
        wide.matrix_world = matrix
        bpy.context.view_layer.update()
        yield wide
    finally:
        bpy.data.objects.remove(wide)
        bpy.data.cameras.remove(data)


@dataclass(frozen=True)
class _Turn:
    """How a camera is moved: degrees to the left and up, and how much closer its lens brings things."""

    side: float = 0.0
    up: float = 0.0
    zoom: float = 1.0


class _Within:
    """The pictures a camera could take from where it stands, cut out of one that shows more."""

    def __init__(self, taken: _Taken, view: _eye.View, turn: Floats) -> None:
        self.taken: _Taken = taken
        self.view: _eye.View = view
        self.turn: Floats = turn  # the camera's, level

    def turned(self, to: _Turn) -> Floats:
        side, up = math.radians(to.side), math.radians(to.up)
        about = np.array(((math.cos(side), -math.sin(side), 0.0), (math.sin(side), math.cos(side), 0.0),
                          (0.0, 0.0, 1.0)))
        tip = np.array(((1.0, 0.0, 0.0), (0.0, math.cos(up), -math.sin(up)), (0.0, math.sin(up), math.cos(up))))
        return np.asarray(about @ self.turn @ tip)

    def cut(self, turn: Floats, zoom: float, across: int) -> Picture | None:
        """The picture for a turned camera; None if it is not all in the wide one."""
        x, y = _spread(self.view)
        step = max(1, len(x) // across)
        x, y = x[step // 2::step] / zoom, y[step // 2::step] / zoom
        rays = np.stack(np.broadcast_arrays(x[None, :], y[:, None], -1.0), axis=-1) @ turn.T
        wide, whole_ = self.taken.view, self.taken.picture
        local = rays @ wide.view_to_world[:3, :3]
        if float(local[..., 2].max()) > -1e-3:
            return None
        clip = wide.to_clip
        u = (clip[0, 0] * local[..., 0] / -local[..., 2] - clip[0, 2]) * 0.5 + 0.5
        v = 0.5 - (clip[1, 1] * local[..., 1] / -local[..., 2] - clip[1, 2]) * 0.5
        if min(float(u.min()), float(v.min())) < 0.0 or max(float(u.max()), float(v.max())) >= 1.0:
            return None
        rows, columns = (v * wide.height).astype(np.int64), (u * wide.width).astype(np.int64)
        subject = None if whole_.subject is None else whole_.subject[rows, columns]
        rise = rays[..., 2] / np.linalg.norm(rays, axis=-1)
        # The subject may be cut off by the frame; how large it is in the open is told by the wide picture.
        open_ = None
        if subject is not None and whole_.whole is not None and whole_.subject is not None:
            open_ = float(subject.mean()) * whole_.whole / max(float(whole_.subject.mean()), 1e-9)
        return replace(whole_, rgb=whole_.rgb[rows, columns], depth=whole_.depth[rows, columns],
                       owner=whole_.owner[rows, columns],
                       rise=rise, roll=_roll(turn), subject=subject, whole=open_)


def _liking(picture: Picture, to: _Turn, most: tuple[float, float], full: float) -> float:
    """How good a picture is when looking for one: less for each fault that the frame can help, for showing less than
    there was to see (``full``), for a focus away from the thirds, and for turning far."""
    found = _composing.measure(picture)
    worth = 100.0 - sum(_HELPED.get(fault.kind, 1.0) * fault.points for fault in _composing.judge(found))
    its = found["subject"]
    x, y = found["draw"] if its is None or its["box"] is None else (0.5 * (its["box"][0] + its["box"][2]),
                                                                    0.5 * (its["box"][1] + its["box"][3]))
    off = min(math.hypot(x - a, y - b) for a in (1 / 3, 2 / 3) for b in (1 / 3, 2 / 3))
    away = abs(to.side) / most[0] + abs(to.up) / max(most[1], 1e-6) + 2.0 * abs(math.log(to.zoom))
    return worth - 80.0 * max(full - found["detail"], 0.0) - 12.0 * max(off - 0.05, 0.0) - 1.5 * away


def _best(within: _Within, most: tuple[float, float], zooms: Sequence[float]) -> _Turn:
    """The turn whose picture is liked best: every so far first, then nearer about the best of them."""
    seen: dict[_Turn, float] = {}
    start = within.cut(within.turn, 1.0, 96)
    full = 0.0 if start is None else float(_composing.measure(start)["detail"])

    def weigh(to: _Turn) -> None:
        if to not in seen and abs(to.side) <= most[0] + 1e-6 and abs(to.up) <= most[1] + 1e-6:
            picture = within.cut(within.turned(to), to.zoom, 96)
            seen[to] = -math.inf if picture is None else _liking(picture, to, most, full)

    steps = (-1.0, -0.5, 0.0, 0.5, 1.0)
    for side in steps:
        for up in steps if most[1] > 0.0 else (0.0,):
            for zoom in zooms:
                weigh(_Turn(side * most[0], up * most[1], zoom))
    for part in (0.25, 0.12):
        for near in sorted(seen, key=lambda to: -seen[to])[:3]:
            for side in (-part, 0.0, part):
                for up in (-part, 0.0, part) if most[1] > 0.0 else (0.0,):
                    weigh(_Turn(near.side + side * most[0], near.up + up * most[1], near.zoom))
    return max(seen, key=lambda to: seen[to])


def _held(camera: bpy.types.Object) -> None:
    """Refuse a camera that something else moves."""
    moved = camera.animation_data
    if camera.library is not None or cast(bpy.types.ID, camera.data).library is not None:
        raise ValueError(f"camera: {camera.name!r} is linked from another file")
    if any(not each.mute for each in camera.constraints):
        raise ValueError(f"camera: {camera.name!r} follows a constraint, which would turn it back")
    if moved is not None and (moved.action is not None or len(moved.drivers) or len(moved.nla_tracks)):
        raise ValueError(f"camera: {camera.name!r} is animated; reframe a copy of it, or a camera without keyframes")


@returns("camera", "changed", "before", "after", "turned", "tipped", "levelled", "lens", "faults",
         nested={"faults": ("kind", "what", "says", "fix", "at", "points")})
def reframe(camera: bpy.types.Object | str | None = None, *,
            subject: bpy.types.Object | str | Sequence[bpy.types.Object | str] | None = None, turn: float = 0.5,
            apply: bool = True,
            size: int = 480, samples: int = 16) -> dict[str, Any]:
    """
    Turn a camera a little, level it and choose its lens so that ``evaluate`` finds less wrong. It stays where it
    stands, and is left as it is when nothing better is found. For another place to stand, see ``agent.shots``.

    :param camera: Default: the scene's camera.
    :param subject: What the picture is of, as in ``evaluate``.
    :param turn: The most to turn, as a share of what the picture shows from its middle to its edge, 0 to 1. 0 only
        levels it.
    :param apply: Turn the camera; False only tells what it would come to.
    :return: ``changed``, the scores ``before`` and ``after``, degrees ``turned`` (to the left) and ``tipped`` (up),
        ``levelled`` (degrees it leaned, clockwise), its ``lens`` in mm, and the ``faults`` that are left, as
        ``evaluate`` has them.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For no camera, one without perspective, or one that a constraint or keyframes turn.
    :raises RuntimeError: When nothing can be rendered here.
    """
    scene = _scene()
    eye = _camera_of(scene, camera)
    _held(eye)
    reach = number(turn, "turn", low=0.0, high=1.0)
    across, count = whole(size, "size", low=192, high=4096), whole(samples, "samples", low=1, high=4096)
    _name, about = _about(scene, subject)
    view = _eye.through(eye, across)
    x, y = _spread(view)
    was = view.view_to_world[:3, :3]
    roll = _roll(was)
    level = was
    if 0.0 < abs(roll) <= _LEVEL:
        cosine, sine = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        level = was @ np.array(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)))
    ends = max(abs(float(x[0])), abs(float(x[-1]))), max(abs(float(y[0])), abs(float(y[-1])))
    more = 1.0 + (_WIDER - 1.0) * max(2.0 * reach, 0.1)
    lean = abs(math.sin(math.radians(roll))) if level is not was else 0.0
    needed = ends[0] + lean * ends[1], ends[1] + lean * ends[0]  # the picture as it leans now is in it too
    wide = needed[0] * min(more, max(_WIDEST / needed[0], 1.05)), needed[1] * min(more, max(_WIDEST / needed[1], 1.05))
    larger = min(4096, round(across * max(wide[0] / ends[0], wide[1] / ends[1])))
    with _wide(scene, eye, level, wide) as looker:
        taken = _take(scene, looker, larger, count, about)
    within = _Within(taken, view, level)
    most = math.degrees(math.atan(ends[0])) * reach, math.degrees(math.atan(ends[1])) * reach
    if taken.picture.indoors and abs(float(level[2, 2])) < 0.03:
        most = most[0], 0.0  # tipped, the walls would lean
    best = _best(within, most, (1.0, 1.25)) if reach > 0.0 else _Turn()

    def judged(turned: Floats, zoom: float) -> tuple[int, list[Fault]]:
        picture = within.cut(turned, zoom, across)
        if picture is None:
            return -1, []
        faults = _composing.judge(_composing.measure(picture))
        return _composing.score(faults), faults

    before, faults = judged(was, 1.0)
    if before < 0:  # a lens so wide that no picture shows more
        faults = _composing.judge(_composing.measure(_take(scene, eye, across, count, about).picture))
        before = _composing.score(faults)
    after, better = judged(within.turned(best), best.zoom)
    straight, only = judged(level, 1.0)
    if after < straight + _GAIN:  # not worth turning: level at the most
        best, after, better = _Turn(), straight, only
    data = cast(bpy.types.Camera, eye.data)
    changed = after > before
    if not changed:
        best, after, better = _Turn(), before, faults
    lens = data.lens * best.zoom
    if changed and apply:
        turned = Matrix(within.turned(best).tolist()).to_4x4()
        turned.translation = eye.matrix_world.translation
        scale = eye.matrix_world.to_scale()
        eye.matrix_world = turned @ Matrix.Diagonal((*scale, 1.0))
        data.lens = lens
        bpy.context.view_layer.update()
    return {"camera": eye.name, "changed": changed, "before": before, "after": after, "turned": round(best.side, 2),
            "tipped": round(best.up, 2), "levelled": round(roll, 2) if changed and level is not was else 0.0,
            "lens": round(lens, 2),
            "faults": _told(better)}


# -- On the way -----------------------------------------------------------------------------------


#: What can be wrong along a path: its title and what helps.
_STRETCHES: dict[str, tuple[str, str]] = {
    "DULL": (
        "Nothing new to see",
        ("Bend the path round a rise or trees, or set something to walk towards: a rock, an old tree, a ruin, a view "
         "opened between the trees")),
    "SHUT_IN": ("Shut in", "Open a gap to one side, or make the path wider here"),
    "LOST": ("The landmark is out of sight", "Open a view of it on the way, or lead the path to where it shows"),
}


def _of_curve(curve: bpy.types.Curve) -> Floats:
    """The points of a curve's first spline, without its thickness."""
    bare = cast(bpy.types.Curve, curve.copy())
    bare.bevel_depth = bare.extrude = 0.0
    bare.bevel_object, bare.taper_object = None, None
    holder = bpy.data.objects.new("agent_composition", bare)
    try:
        mesh = cast(bpy.types.Mesh, holder.to_mesh())
        points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        holder.to_mesh_clear()
    finally:
        bpy.data.objects.remove(holder)
        bpy.data.curves.remove(bare)
    joined = ends.reshape(-1, 2)
    breaks = np.flatnonzero(joined[:, 1] != joined[:, 0] + 1)
    last = int(breaks[0]) if len(breaks) else len(joined)
    return points.reshape(-1, 3)[:last + 1].astype(np.float64)


def _of_road(mesh: bpy.types.Mesh) -> Floats | None:
    """The middle of a landscape's road; None for any other mesh."""
    from .landscape.roads import read

    points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    road = read(points.reshape(-1, 3).astype(np.float64))
    return None if road is None else road.course


def _course(path: object) -> tuple[str | None, Floats]:
    """The points of a path: a curve's, a landscape road's, or those given."""
    if isinstance(path, (str, bpy.types.Object)):
        obj = bpy.data.objects.get(path) if isinstance(path, str) else path
        if obj is None:
            raise ValueError(f"path: there is no object {shown(path)}")
        data, local = obj.data, None
        if isinstance(data, bpy.types.Curve) and len(data.splines):
            local = _of_curve(data)
        elif isinstance(data, bpy.types.Mesh):
            local = _of_road(data)
        if local is None or len(local) < 2:
            raise ValueError(f"path: {obj.name!r} is neither a curve nor a road of a landscape")
        matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
        return obj.name, local @ matrix[:3, :3].T + matrix[:3, 3]
    if not isinstance(path, Sequence) and not isinstance(path, np.ndarray):
        raise TypeError(f"path must be a curve, a road or a list of points, not {shown(path)}")
    try:
        given = np.asarray(path, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError("path must be a list of points, each x, y and z") from error
    if given.ndim != 2 or given.shape[1] != 3 or len(given) < 2 or not np.isfinite(given).all():
        raise ValueError("path must be at least two points, each a finite x, y and z")
    return None, given


def _marks(where: Stage, watch: object, scene: bpy.types.Scene, ground: Any) -> list[tuple[_walking.Target, Any]]:
    """The landmarks to look out for."""
    owners, solid = list(where.owners), ~ground
    chosen: list[tuple[str, list[bpy.types.Object]]] = []
    if watch is None:
        tall = [(obj, float(np.ptp(np.array([(obj.matrix_world @ Vector(corner))[2] for corner in obj.bound_box]))))
                for obj, is_solid in zip(owners, solid, strict=True) if is_solid]
        usual = float(np.median([height for _obj, height in tall])) if tall else 0.0
        tall = [(obj, height) for obj, height in tall if height >= max(8.0, 1.5 * usual)
                or (height >= 8.0 and len(tall) < 4)]
        chosen = [(obj.name, [obj]) for obj, _height in sorted(tall, key=lambda one: (-one[1], one[0].name))[:3]]
    else:
        several = [watch] if isinstance(watch, (str, bpy.types.Object)) else watch
        if not isinstance(several, Sequence) or not several:
            raise TypeError(f"watch must be an object, its name, or a list of them, not {shown(watch)}")
        for one in several:
            name, objects = _about(scene, one)
            chosen.append((name or objects[0].name, objects))
    found: list[tuple[_walking.Target, Any]] = []
    for name, objects in chosen:
        mine = where.index(objects)
        mark = _walking.target(where, name, mine)
        if mark is None:
            raise ValueError(f"watch: {name!r} has nothing that shows")
        found.append((mark, mine))
    return found


def _place(point: Floats) -> list[float]:
    return [round(float(value), 2) for value in point]


@returns("path", "length", "sight", "new", "stretches", "landmarks", "reveals", "pictures",
         nested={"stretches": ("kind", "what", "says", "fix", "start", "end", "at"),
                 "landmarks": ("object", "share", "first", "tallest", "gone"),
                 "reveals": ("along", "at", "new", "objects")})
def walk(path: bpy.types.Object | str | Sequence[Sequence[float]], *,
         watch: bpy.types.Object | str | Sequence[bpy.types.Object | str] | None = None, dull: float = 90.0,
         height: float = 1.7,
         pictures: str | Path | None = None, size: int = 384, samples: int = 16) -> dict[str, Any]:
    """
    Walk along a path and tell what there is to see: where nothing new comes into sight for long, where one is shut
    in, and where something shows for the first time. The scene is left as it is.

    :param path: A curve, a road of a landscape, or points (x, y, z) on the ground. A curve's first spline counts.
    :param watch: The landmarks to look out for (objects or their names); one that is out of sight for long is told as
        well. Default: up to three things that are taller than the rest.
    :param dull: How many metres may pass with nothing new before that is told; 90 m are a minute's walk.
    :param height: Of the eye above the ground, metres.
    :param pictures: Also save pictures of the way ahead at the places that are told about, six at most, as this PNG.
    :param size: The longer side of each picture, in pixels.
    :return: ``length`` in metres, how far one usually sees (``sight``) and which share of it is a view that opened in
        the last 30 m (``new``); the ``stretches`` with something wrong, each its ``kind`` (DULL, SHUT_IN, LOST),
        ``what``, ``says``, ``fix``, ``start`` and ``end`` in metres along the path and the place ``at`` its middle;
        the ``landmarks``, each with the ``share`` of the way it shows, where ``first``, how ``tallest`` in degrees,
        and its longest time ``gone`` in metres; and the ``reveals``: how far ``along``, ``at`` which place, the share
        that is ``new`` and which ``objects`` come into sight.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown path or landmark, or a path shorter than 2 m.
    :raises RuntimeError: When pictures are asked for and nothing can be rendered here.
    """
    scene = _scene()
    tall, long_ = number(height, "height", low=0.1, high=100.0), number(dull, "dull", low=10.0)
    across, count = whole(size, "size", low=96, high=4096), whole(samples, "samples", low=1, high=4096)
    name, given = _course(path)
    points, at = _walking.resampled(given, 4.0, 240)
    if at[-1] < 2.0:
        raise ValueError(f"path must be at least 2 m long, not {float(at[-1]):.3g} m")
    where = stage(scene)
    ground, under = _walking.grounds(where, points)
    marks = _marks(where, watch, scene, ground)
    down = np.broadcast_to(np.array((0.0, 0.0, -1.0)), points.shape)
    _owner, _triangle, below = where.cast(points + np.array((0.0, 0.0, 1.0)), down)
    points[:, 2] += np.where(below < 4.0, 1.0 - below, 0.0)
    eyes = points + np.array((0.0, 0.0, tall))
    along = _walking.look(where, eyes, at, ground, under, marks)
    told: list[dict[str, Any]] = []
    for kind, first, last in _walking.stretches(along, watch is not None, long_):
        long = float(at[last] - at[first])
        says = {"DULL": f"For {long:.0f} m it looks much the same, and nothing new comes into sight",
                "SHUT_IN": f"For {long:.0f} m one sees no more than {np.median(along.open[first:last + 1]):.0f} m to any side",
                "LOST": f"For {long:.0f} m there is no sight of {' or '.join(mark.name for mark, _mine in marks)}"}[kind]
        told.append({"kind": kind, "what": _STRETCHES[kind][0], "says": says, "fix": _STRETCHES[kind][1],
                     "start": round(float(at[first]), 1), "end": round(float(at[last]), 1),
                     "at": _place(points[(first + last) // 2])})
    landmarks, shows = [], along.marks >= _walking.SMALLEST
    for column, (mark, _mine) in enumerate(marks):
        there = np.flatnonzero(shows[:, column])
        if watch is None and not len(there):
            continue
        gone = max((float(at[b] - at[a]) for a, b in _walking.runs(~shows[:, column], at, 0.0)), default=0.0)
        landmarks.append({"object": mark.name, "share": round(float(shows[:, column].mean()), 3),
                          "first": round(float(at[there[0]]), 1) if len(there) else None,
                          "tallest": round(float(along.marks[:, column].max()), 1), "gone": round(gone, 1)})
    reveals = _reveals(along, shows, [mark.name for mark, _mine in marks], points)
    saved = None
    if pictures is not None:
        saved = _strip(Path(bpy.path.abspath(str(pictures))), scene, along, told, reveals, across, count)
    found = {"path": name, "length": round(float(at[-1]), 1), "sight": round(float(np.median(along.sight)), 1),
             "new": round(float(along.new[at >= _walking.BACK].mean()) if (at >= _walking.BACK).any() else 0.0, 3),
             "stretches": told, "landmarks": landmarks, "reveals": reveals, "pictures": None if saved is None
             else str(saved)}
    scene[WALKED] = json.dumps(found)
    return found


def _reveals(along: _walking.Along, shows: Any, names: Sequence[str], points: Floats) -> list[dict[str, Any]]:
    """Where much comes into sight at once, or a landmark for the first time; no two within 30 m, the greatest kept."""
    first = np.zeros(shows.shape, dtype=np.bool_)
    for column in range(shows.shape[1]):
        there = np.flatnonzero(shows[:, column])
        if len(there) and there[0] > 0:
            first[there[0], column] = True
    worth = np.where(along.new > 0.2, along.new, 0.0) + first.sum(axis=1)
    kept: list[int] = []
    for index in np.argsort(-worth, kind="stable"):
        if worth[index] <= 0.0 or len(kept) >= 8:
            break
        if all(abs(along.at[index] - along.at[other]) >= _walking.BACK for other in kept):
            kept.append(int(index))
    return [{"along": round(float(along.at[index]), 1), "at": _place(points[index]),
             "new": round(float(along.new[index]), 3),
             "objects": [name for name, shown_ in zip(names, first[index], strict=True) if shown_]}
            for index in sorted(kept)]


def _strip(path: Path, scene: bpy.types.Scene, along: _walking.Along, told: Sequence[Mapping[str, Any]],
           reveals: Sequence[Mapping[str, Any]], size: int, samples: int) -> Path:
    """Pictures of the way ahead where something is told about, else at the start, the middle and near the end."""
    places = [(0.5 * (one["start"] + one["end"]), str(one["what"]).lower()) for one in told]
    places += [(one["along"], ("first sight of " + ", ".join(one["objects"])) if one["objects"] else "a view opens")
               for one in reveals]
    if not places:
        places = [(share * float(along.at[-1]), "nothing wrong found") for share in (0.05, 0.5, 0.85)]
    places = sorted(places[:6])
    data = bpy.data.cameras.new("agent_composition")
    data.lens, data.clip_end = 24.0, 1e5
    camera = bpy.data.objects.new("agent_composition", data)
    scene.collection.objects.link(camera)
    cells: list[Floats] = []
    try:
        for far, _words in places:
            eye, ahead = (np.array([np.interp(value, along.at, along.eyes[:, k]) for k in range(3)]) for value in
                          (min(far, float(along.at[-1]) - 1.0), min(far + 15.0, float(along.at[-1]))))
            way = Vector((ahead - eye).tolist())
            way.z *= 0.5
            camera.matrix_world = Matrix.LocRotScale(eye.tolist(), way.to_track_quat('-Z', 'Y'), None)
            bpy.context.view_layer.update()
            cells.append(_colours(scene, camera, size, samples))
    finally:
        bpy.data.objects.remove(camera)
        bpy.data.cameras.remove(data)
    grid = _image.grid(cells, columns=min(3, len(cells)), origin="TOP", label_px=max(16, size // 22),
                       labels=[f"{far:.0f} m: {words}" for far, words in places])
    path.parent.mkdir(parents=True, exist_ok=True)
    return _image.write(path, grid, origin="TOP")
